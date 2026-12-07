typedef unsigned long DWORD;
typedef int BOOL;
typedef unsigned short WORD;
typedef unsigned short WCHAR;
typedef WCHAR *LPWSTR;
typedef const WCHAR *LPCWSTR;
typedef void *HANDLE;
typedef void *LPVOID;
typedef struct {
    DWORD cb; LPWSTR lpReserved, lpDesktop, lpTitle;
    DWORD dwX,dwY,dwXSize,dwYSize,dwXCountChars,dwYCountChars,dwFillAttribute,dwFlags;
    WORD wShowWindow,cbReserved2; unsigned char *lpReserved2;
    HANDLE hStdInput,hStdOutput,hStdError;
} STARTUPINFOW;
typedef struct {HANDLE hProcess,hThread; DWORD dwProcessId,dwThreadId;} PROCESS_INFORMATION;
#define IMPORT __declspec(dllimport)
IMPORT DWORD __stdcall GetModuleFileNameW(HANDLE,LPWSTR,DWORD);
IMPORT BOOL __stdcall CreateProcessW(LPCWSTR,LPWSTR,LPVOID,LPVOID,BOOL,DWORD,LPVOID,LPCWSTR,STARTUPINFOW*,PROCESS_INFORMATION*);
IMPORT DWORD __stdcall WaitForSingleObject(HANDLE,DWORD);
IMPORT BOOL __stdcall GetExitCodeProcess(HANDLE,DWORD*);
IMPORT BOOL __stdcall CloseHandle(HANDLE);
IMPORT void __stdcall ExitProcess(unsigned int);
IMPORT int __stdcall MessageBoxW(HANDLE,LPCWSTR,LPCWSTR,unsigned int);
#define HIDDEN 0x08000000u
#define CONSOLE 0x00000010u
#define ERR 0x10u
static WCHAR folder[32768];
static WCHAR cmd[2048];
static STARTUPINFOW si;
static PROCESS_INFORMATION pi;
static int len(LPCWSTR s){int n=0;while(s[n])++n;return n;}
static void append(LPWSTR dest,LPCWSTR tail){int n=len(dest);while(*tail)dest[n++]=*tail++;dest[n]=0;}
static void fail(LPCWSTR msg){MessageBoxW(0,msg,L"Knacked",ERR);ExitProcess(1);}
static DWORD run(LPCWSTR python,LPCWSTR args,DWORD flags){
    DWORD result=1;
    cmd[0]=0;append(cmd,python);append(cmd,args);
    si.cb=sizeof(si);
    if(!CreateProcessW(0,cmd,0,0,0,flags,0,folder,&si,&pi))return 0xffffffffu;
    CloseHandle(pi.hThread);
    if(WaitForSingleObject(pi.hProcess,0xffffffffu)==0)GetExitCodeProcess(pi.hProcess,&result);
    CloseHandle(pi.hProcess);
    return result;
}
void mainCRTStartup(void){
    DWORD n=GetModuleFileNameW(0,folder,32768);
    if(!n||n>=32755)fail(L"Cannot locate the Knacked installation folder.");
    while(n && folder[n-1]!=L'\\' && folder[n-1]!=L'/')--n;
    if(!n)fail(L"Cannot locate the Knacked installation folder.");
    folder[n]=0;append(folder,L"ReKnacked");
    LPCWSTR python=L"py -3";
    LPCWSTR version=L" -c \"import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)\"";
    LPCWSTR check=L" -c \"from PySide6 import QtCore, QtGui, QtWidgets; import numpy; from PIL import Image\"";
    if(run(python,version,HIDDEN)!=0){
        python=L"python";
        if(run(python,version,HIDDEN)!=0)fail(L"Python 3.10 or later is required, and the ReKnacked folder must be beside Knacked.exe. Install Python or check the folder, then try again.");
    }
    if(run(python,check,HIDDEN)!=0){
        int answer=MessageBoxW(0,L"Knacked needs PySide6-Essentials, NumPy and Pillow. One or more requirements are missing or cannot be imported.\n\nInstall requirements now? This may require internet access.",L"Knacked - Missing requirements",0x4u|0x20u|0x100u);
        if(answer!=6)ExitProcess(0);
        if(run(python,L" -m pip install -r requirements.txt",CONSOLE)!=0||run(python,check,HIDDEN)!=0)fail(L"Installation failed or a required module still cannot be imported. Run ReKnacked\\Launch.cmd to see the diagnostic output.");
    }
    DWORD result=run(python,L" knacked_character.py --ui",HIDDEN);
    if(result!=0)fail(L"Knacked could not start or exited with an error. Run ReKnacked\\Launch.cmd to see the diagnostic output.");
    ExitProcess(0);
}
