
import math
import sys
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QRectF, QSize
from PySide6.QtGui import QColor, QPainter, QPixmap, QPen, QPainterPath, QFont, QIcon, QTextCursor, QTextCharFormat, QPalette
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QCheckBox, QPlainTextEdit, QProgressBar, QFileDialog, QFrame,
    QSizePolicy, QMessageBox, QScrollArea)
from job import Job, MAX_WORKERS
from knacked_character import default_output_path
from relic_motion import RelicMotion, ASSETS
from windows_icons import configure_app_id, WindowsIcons

QSS = '''
QWidget {font-family: Arial; font-size: 16px; color: #fffdf6;}
QLabel#fieldLabel {font-size: 20px; font-weight: 700;}
QLabel#workerLabel, QCheckBox {font-weight: 600;}
QPushButton {border:1px solid rgba(255,249,224,92); border-radius:0px; background:rgba(51,34,16,122); font-size:15px; font-weight:700; padding:0px 20px;}
QPushButton:hover:enabled, QPushButton:focus:enabled {background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 white,stop:.8 #fffdf5,stop:1 #fff0bf); color:#242424; border-color:white;}
QPushButton:disabled {background:rgba(51,34,16,59); color:rgba(255,253,246,122); border-color:rgba(255,249,224,44);}
QPushButton#step {border:none; background:transparent; font-size:22px; font-weight:400; padding:0;}
QPushButton#step:hover:enabled {background:#fff9ea; color:#252019;}
QFrame#stepper {background:rgba(57,42,28,102);border:1px solid rgba(255,249,224,92);}
QFrame#line {background:rgba(255,249,224,92); border:none;}
QFrame#pathBox {background:rgba(39,29,17,153);border:1px solid rgba(255,249,224,92);}
QFrame#pathBox[focused="true"] {border-color:#fff6dc;}
QLineEdit {border:none; background:transparent; font-size:15px; selection-background-color:#f9e4a8; selection-color:#2a251c; padding:0;}
QCheckBox {spacing:10px;}
QCheckBox::indicator {width:20px;height:20px;border:1px solid #f1e5ca;background:rgba(56,43,27,119);border-radius:0;}
QCheckBox::indicator:checked {background:white;image:none;}
QCheckBox::indicator:focus {border-color:white;}
QPlainTextEdit {background:rgba(32,25,18,194);border:1px solid rgba(255,249,224,92);color:#f5ecdb; font-family:Consolas,'Courier New',monospace;font-size:12px;padding:15px 17px;selection-background-color:#f9e4a8;selection-color:#2a251c;}
QScrollBar:vertical {width:8px; background:transparent; margin:0;}
QScrollBar::handle:vertical {background:rgba(199,174,124,102); min-height:22px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0px;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QProgressBar {background:rgba(45,33,21,140);border:1px solid rgba(240,219,161,77);border-radius:0;text-align:center;}
QProgressBar::chunk {background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #e5bd65,stop:1 #fff7ce);}
QScrollArea {border:none;background:transparent;}
'''

def cursor(widget):
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget

def button(text, width=None, height=44):
    w=cursor(QPushButton(text));w.setFixedHeight(height)
    if width: w.setFixedWidth(width)
    return w

def line():
    w=QFrame();w.setObjectName('line');w.setFixedHeight(1);return w

def hbox(parent=None, spacing=8):
    w=QHBoxLayout(parent);w.setContentsMargins(0,0,0,0);w.setSpacing(spacing);return w

def vbox(parent=None, spacing=0):
    w=QVBoxLayout(parent);w.setContentsMargins(0,0,0,0);w.setSpacing(spacing);return w

class FolderIcon(QWidget):
    def __init__(self):
        super().__init__();self.setFixedSize(16,16)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.setPen(QPen(QColor('#e4d7b9'),1));p.scale(16/24,16/24)
        shape=QPainterPath();shape.moveTo(3,6);shape.lineTo(10,6);shape.lineTo(12,9);shape.lineTo(21,9);shape.lineTo(21,20);shape.lineTo(3,20);shape.closeSubpath();p.drawPath(shape)

class PathEdit(QLineEdit):
    def focusInEvent(self,e):
        super().focusInEvent(e);self.refresh(True)
    def focusOutEvent(self,e):
        super().focusOutEvent(e);self.refresh(False)
    def refresh(self,focused):
        p=self.parentWidget();p.setProperty('focused',focused);p.style().unpolish(p);p.style().polish(p);p.update()

class RelicTitle(QWidget):
    def __init__(self):
        super().__init__();self.setAccessibleName('KNACKED');self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        self.motion=RelicMotion();self.atlas=QPixmap(str(ASSETS/'relic_atlas.png'))
        if self.atlas.isNull(): raise RuntimeError('Missing original relic sprite atlas.')
        self.sprites=[self.atlas.copy(p.sx,p.sy,p.w,p.h) for p in self.motion.parts]
        self.last=time.monotonic();self.timer=QTimer(self);self.timer.setTimerType(Qt.TimerType.PreciseTimer);self.timer.timeout.connect(self.tick);self.timer.start(16)
        self.setFixedHeight(166)
    def resizeEvent(self,event):
        self.setFixedHeight(round(min(self.width(),850)*self.motion.height/self.motion.width));super().resizeEvent(event)
    def tick(self):
        now=time.monotonic();elapsed=now-self.last;self.last=now
        if self.isVisible() and not self.window().isMinimized(): self.motion.advance(elapsed);self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale=min(self.width(),850)/self.motion.width;p.translate((self.width()-self.motion.width*scale)/2,0);p.scale(scale,scale)
        for piece,sprite in zip(self.motion.parts,self.sprites):
            p.save();p.translate(piece.x,piece.y);p.rotate(math.degrees(piece.a));p.drawPixmap(QRectF(-piece.w/2,-piece.h/2,piece.w,piece.h),sprite,QRectF(sprite.rect()));p.restore()

class Background(QWidget):
    def __init__(self):
        super().__init__();self.bg=QPixmap(str(ASSETS/'background.jpg'))
        if self.bg.isNull(): raise RuntimeError('Missing background asset.')
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        
        w,h=self.width(),self.height();s=max(w/self.bg.width(),h/self.bg.height());bw,bh=self.bg.width()*s,self.bg.height()*s
        p.drawPixmap(QRectF((w-bw)/2,(h-bh)/2,bw,bh),self.bg,QRectF(self.bg.rect()))

class Window(Background):
    def __init__(self,job=None):
        super().__init__();self.setWindowTitle('Knacked');self.setWindowIcon(QIcon(str(ASSETS/'knacked.ico')));self.resize(1200,850);self.setMinimumSize(720,560)
        self.native_icons=WindowsIcons(self, ASSETS)
        self.job=job or Job();self.generation=0;self.offset=0;self.workers=min(2,MAX_WORKERS);self.closing=False
        outer=vbox(self);scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff);scroll.viewport().setAutoFillBackground(False);scroll.setStyleSheet('QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}');outer.addWidget(scroll)
        wrap=QWidget();wrap.setAutoFillBackground(False);scroll.setWidget(wrap);center=hbox(wrap,0);center.setAlignment(Qt.AlignmentFlag.AlignHCenter|Qt.AlignmentFlag.AlignTop)
        shell=QWidget();shell.setMaximumWidth(1120);shell.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred);center.addWidget(shell,1)
        lay=vbox(shell);lay.setContentsMargins(48,40,48,38);lay.addSpacing(12);self.title=RelicTitle();lay.addWidget(self.title);lay.addSpacing(18);lay.addWidget(line());lay.addSpacing(28)
        self.source,self.folder,self.file=self.path_row(lay,'Game source','Select player.cdata or an unpacked game folder idc',('Folder','File'));lay.addSpacing(20)
        self.output,self.browse=self.path_row(lay,'Output folder',str(default_output_path()),('Browse',));lay.addSpacing(20);lay.addWidget(line());lay.addSpacing(17)
        opts=QHBoxLayout();opts.setSpacing(14);self.relics=cursor(QCheckBox('Also export individual relic meshes'));opts.addWidget(self.relics);opts.addStretch(1)
        label=QLabel('Parallel Workers');label.setObjectName('workerLabel');opts.addWidget(label)
        step=QFrame();step.setObjectName('stepper');step.setFixedSize(108,36);step_l=hbox(step,0);step_l.setContentsMargins(1,1,1,1)
        self.minus=button('−',34,34);self.minus.setObjectName('step');self.minus.setAccessibleName('Decrease workers');step_l.addWidget(self.minus)
        self.count=QLabel();self.count.setAlignment(Qt.AlignmentFlag.AlignCenter);self.count.setFixedWidth(38);step_l.addWidget(self.count)
        self.plus=button('+',34,34);self.plus.setObjectName('step');self.plus.setAccessibleName('Increase workers');step_l.addWidget(self.plus);opts.addWidget(step);lay.addLayout(opts);lay.addSpacing(17);lay.addWidget(line());lay.addSpacing(23)
        self.log=QPlainTextEdit();self.log.setAccessibleName('Extraction log');self.log.setReadOnly(True);self.log.setUndoRedoEnabled(False);self.log.setFixedHeight(184);self.log.setMaximumBlockCount(12000);lay.addWidget(self.log);lay.addSpacing(13)
        self.progress=QProgressBar();self.progress.setAccessibleName('Extraction progress');self.progress.setTextVisible(False);self.progress.setRange(0,100);self.progress.setValue(0);self.progress.setFixedHeight(5);lay.addWidget(self.progress);lay.addSpacing(18)
        actions=hbox(spacing=12);self.open=button('Open Output',170);self.open.setEnabled(False);self.extract=button('Extract Characters');actions.addWidget(self.open);actions.addWidget(self.extract,1);lay.addLayout(actions);lay.addStretch(1)
        self.folder.clicked.connect(lambda:self.pick(False,False));self.file.clicked.connect(lambda:self.pick(True,False));self.browse.clicked.connect(lambda:self.pick(False,True));self.minus.clicked.connect(lambda:self.change_workers(-1));self.plus.clicked.connect(lambda:self.change_workers(1));self.extract.clicked.connect(self.start_or_cancel);self.open.clicked.connect(self.open_output)
        self.change_workers(0);self.poll_timer=QTimer(self);self.poll_timer.timeout.connect(self.poll);self.poll_timer.start(100)

    def path_row(self,layout,title,placeholder,buttons):
        label=QLabel(title);label.setObjectName('fieldLabel');layout.addWidget(label);layout.addSpacing(7)
        row=hbox();box=QFrame();box.setObjectName('pathBox');box.setFixedHeight(44);l=hbox(box,12);l.setContentsMargins(13,0,13,0);l.addWidget(FolderIcon());entry=PathEdit();entry.setAccessibleName(title);entry.setPlaceholderText(placeholder);palette=entry.palette();palette.setColor(QPalette.ColorRole.PlaceholderText,QColor('#e2d4b9'));entry.setPalette(palette);l.addWidget(entry,1);label.setBuddy(entry);row.addWidget(box,1)
        controls=[button(t,104) for t in buttons]
        for b in controls:row.addWidget(b)
        layout.addLayout(row);return (entry,*controls)

    def pick(self,file,output):
        entry=self.output if output else self.source;initial=entry.text().strip().strip('"');p=Path(initial) if initial else (default_output_path() if output else Path.home())
        if not p.is_dir():p=p.parent
        if file: path,_=QFileDialog.getOpenFileName(self,'Select player.cdata',str(p),'Knack archive (*.cdata)')
        else:path=QFileDialog.getExistingDirectory(self,'Select output folder' if output else 'Select unpacked game folder',str(p))
        if path:entry.setText(path)

    def change_workers(self,delta):
        self.workers=max(1,min(MAX_WORKERS,self.workers+delta));self.count.setText(str(self.workers));active=self.job.status not in ('running','cancelling');self.minus.setEnabled(active and self.workers>1);self.plus.setEnabled(active and self.workers<MAX_WORKERS)

    def start_or_cancel(self):
        if self.job.status=='running': self.job.stop();self.poll();return
        if self.job.status=='cancelling':return
        try:
            self.job.start(dict(source=self.source.text(),output=self.output.text(),relics=self.relics.isChecked(),workers=self.workers));self.poll()
        except Exception as e:self.append_event({'time':time.strftime('%H:%M:%S'),'kind':'ERROR','message':str(e)})

    def open_output(self):
        try:self.job.open_output()
        except Exception as e:self.append_event({'time':time.strftime('%H:%M:%S'),'kind':'ERROR','message':str(e)})

    def append_event(self,event):
        sb=self.log.verticalScrollBar();follow=sb.maximum()-sb.value()<24;previous=sb.value();cur=QTextCursor(self.log.document());cur.movePosition(QTextCursor.MoveOperation.End)
        if not self.log.document().isEmpty():cur.insertBlock()
        fmt=QTextCharFormat();fmt.setForeground(QColor('#c9bca4'));cur.insertText('['+event['time']+'] ',fmt)
        kind=event['kind'];fmt.setForeground(QColor('#f4c679' if kind in ('ERROR','WARN') else '#e0c38b'));cur.insertText(kind.ljust(5)+'  ',fmt);fmt.setForeground(QColor('#fff8e9' if kind in ('STAGE','OK') else '#f5ecdb'));cur.insertText(event['message'],fmt)
        sb.setValue(sb.maximum() if follow else previous)

    def poll(self):
        r=self.job.snapshot(self.generation,self.offset)
        if r['generation']!=self.generation:self.log.clear();self.generation=r['generation'];self.offset=0
        for e in r['events']:self.append_event(e)
        self.offset=r['offset'];self.progress.setValue(r['progress']);status=r['status'];active=status in ('running','cancelling')
        self.extract.setText('Cancelling…' if status=='cancelling' else 'Cancel' if active else 'Extract Characters');self.extract.setEnabled(status!='cancelling' and not self.closing)
        for w in (self.folder,self.file,self.browse,self.source,self.output,self.relics):w.setEnabled(not active and not self.closing)
        self.open.setEnabled(r['can_open'] and not active and not self.closing);self.change_workers(0)
        if self.closing and not active and (self.job.thread is None or not self.job.thread.is_alive()):self.close()

    def showEvent(self,event):
        super().showEvent(event)
        QTimer.singleShot(0, self.native_icons.apply)

    def nativeEvent(self,eventType,message):
        
        if hasattr(self, "native_icons") and self.native_icons.needs_refresh(message):
            QTimer.singleShot(0, self.native_icons.apply)
        return super().nativeEvent(eventType,message)

    def closeEvent(self,event):
        if self.job.status in ('running','cancelling') or (self.job.thread and self.job.thread.is_alive()):
            if not self.closing:
                answer=QMessageBox.question(self,'Cancel extraction?','An extraction is running. Cancel it and close Knacked?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
                if answer==QMessageBox.StandardButton.Yes:self.closing=True;self.job.stop();self.poll()
            event.ignore();return
        self.poll_timer.stop();self.title.timer.stop();event.accept()

def launch():
    configure_app_id()
    app=QApplication.instance() or QApplication(sys.argv[:1]);app.setApplicationName('Knacked');app.setWindowIcon(QIcon(str(ASSETS/'knacked.ico')));app.setStyle('Fusion');app.setStyleSheet(QSS);app.setFont(QFont('Arial',11));window=Window();window.show();return app.exec()

if __name__=='__main__':sys.exit(launch())
