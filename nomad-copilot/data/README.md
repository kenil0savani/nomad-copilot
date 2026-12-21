# Getting the N-BaIoT data

The data is **not** stored in this repository (it is about 7 GB after unpacking).

N-BaIoT was published by Meidan et al. (2018) and is licensed under CC BY 4.0.
Real network traffic of 9 IoT devices, normal (benign) and infected by the Mirai
and BASHLITE (gafgyt) botnets, 115 features per row, 7,062,606 rows in total.

## Option 1: official UCI download (recommended)

1. Download the zip (about 1.7 GB) from
   https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot
2. Unzip it into `data/nbaiot/`. You get one folder per device, for example
   `data/nbaiot/Danmini_Doorbell/`.
3. Inside every device folder, extract the two `.rar` files **into their own folder**
   (on Windows with 7-Zip: right click, then "7-Zip", then "Extract to gafgyt_attacks\").
   This matters, because both archives contain a file called `scan.csv`.

   ```
   data/nbaiot/Danmini_Doorbell/
   ├── benign_traffic.csv
   ├── gafgyt_attacks/   combo.csv, junk.csv, scan.csv, tcp.csv, udp.csv
   └── mirai_attacks/    ack.csv, scan.csv, syn.csv, udp.csv, udpplain.csv
   ```
   Devices 3 (Ennio_Doorbell) and 7 (Samsung_SNH_1011_N_Webcam) have no Mirai data.
4. After extracting, you can delete the `.rar` files to save space.

## Option 2: flat files

If you already have files named `1.benign.csv`, `1.gafgyt.combo.csv`,
`1.mirai.ack.csv`, ... `9.mirai.udpplain.csv` (89 files), put them all directly
into `data/nbaiot/`. The code finds both layouts by itself.

## Check

```bash
python scripts/run_experiment.py --quick
```
The first lines of the output show how many files were found (it should be 89).
The first run counts the rows of every file once and saves the counts in
`data/nbaiot/.row_counts.json`, so later runs start faster.
