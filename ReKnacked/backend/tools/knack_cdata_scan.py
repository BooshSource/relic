
import argparse, json, struct, re, hashlib
from pathlib import Path
from collections import Counter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", nargs="?", default="CUSA00068/data/cdata/player.cdata")
    ap.add_argument("--out", default="AssetResearch/cdata_scan")
    a = ap.parse_args()
    src = Path(a.archive)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    total = src.stat().st_size
    rows, counts, errors = [], Counter(), []
    with src.open("rb") as f:
        preamble = f.read(16)
        pos = 16
        while pos + 8 <= total:
            f.seek(pos)
            tag_raw, size = struct.unpack("<4sI", f.read(8))
            end = pos + size + 4
            if not re.fullmatch(rb"[A-Z0-9_]{4}", tag_raw) or size < 4 or end > total:
                errors.append({"offset":pos,"tag_hex":tag_raw.hex(),"declared_size":size,"remaining":total-pos})
                break
            tag = tag_raw.decode("ascii")
            counts[tag] += 1
            row = {"offset":pos,"tag":tag,"size_field":size,"total_bytes":size+4}
            if tag in ("FILE","SCEN") and size >= 28:
                fields = struct.unpack("<6I",f.read(24))
                name_len = fields[0]
                row["fields"] = list(fields)
                if name_len <= min(8192,end-f.tell()):
                    name = f.read(name_len).split(b"\0",1)[0].decode("utf-8","replace")
                    row["name"] = name
                    if tag == "SCEN":
                        row["scene_index"] = fields[2]
                    else:
                        extra, payload_len, padded_len = fields[1:4]
                        payload_start = f.tell()+extra
                        if payload_start+payload_len <= end and payload_len <= padded_len:
                            row.update(payload_offset=payload_start,payload_bytes=payload_len)
                            if payload_len <= 2*1024*1024:
                                f.seek(payload_start)
                                payload = f.read(payload_len)
                                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).name)
                                md = out / "metadata"
                                md.mkdir(exist_ok=True)
                                (md / f"{pos:08x}_{safe}").write_bytes(payload)
                                row["payload_sha256"] = hashlib.sha256(payload).hexdigest()
            else:
                
                if counts[tag] <= 4:
                    f.seek(pos)
                    (samples / f"{pos:08x}_{tag}.bin").write_bytes(f.read(min(size+4,262144)))
            rows.append(row)
            pos = end
        if pos != total and not errors:
            errors.append({"offset":pos,"remaining":total-pos})
    report = {"archive":str(src),"bytes":total,"preamble_hex":preamble.hex(),
              "parsed_until":pos,"chunk_counts":dict(counts),"errors":errors,"chunks":rows}
    (out/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="chunks"},indent=2))
    print("Results:",out.resolve())
if __name__ == "__main__":
    main()
