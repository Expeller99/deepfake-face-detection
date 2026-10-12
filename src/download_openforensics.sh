#!/bin/zsh
# Загрузка OpenForensics (Zenodo 5528418, CC BY 4.0): Val -> Test-Dev -> Train. Докачка (-C -) и распаковка.
cd "$(dirname $0)/../data/openforensics"
B="https://zenodo.org/records/5528418/files"
for f in Val.zip Test-Dev_part_1.zip Test-Dev_part_2.zip Train_part_1.zip Train_part_2.zip Train_part_3.zip Train_part_4.zip Train_part_5.zip; do
  if [ -f "zips/$f.done" ]; then echo "skip $f"; continue; fi
  echo "$(date '+%H:%M:%S') start $f"
  until curl -sSL -C - --retry 5 -o "zips/$f" "$B/$f?download=1"; do echo "retry $f"; sleep 10; done
  if unzip -tq "zips/$f" >/dev/null 2>&1; then
    unzip -q -o "zips/$f" -d images && rm "zips/$f" && touch "zips/$f.done" && echo "$(date '+%H:%M:%S') done $f"
  else echo "BROKEN $f"; fi
done
echo ALL_DONE
