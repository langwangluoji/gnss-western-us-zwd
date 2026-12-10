"""Single-process local v2.5 campaign launcher (Windows OS file lock)."""
import msvcrt
import json
from research.ground_field_v2.v25_run import ROOT,OUT,EVIDENCE,main
from gnss_field.ground_field.data import sha


def guarded_main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((EVIDENCE/'execution_manifest.json').read_text(encoding='utf8'))
    if not manifest['tests_passed'] or not manifest['review_passed']:raise SystemExit('Execution verification not complete')
    for name,digest in manifest['source_hashes'].items():
        if sha(ROOT/name)!=digest:raise SystemExit('Source changed after verification: '+name)
    with (OUT/'campaign.lock').open('a+b') as stream:
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise SystemExit('Another v2.5 campaign owns this output directory')
        try:main()
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':guarded_main()
