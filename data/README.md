# Getting the N-BaIoT data

The data is not in this repo because it is around 7 GB after unpacking, so you need to
download it yourself.

N-BaIoT was published by Meidan et al. (2018) under the CC BY 4.0 licence. It has real network
traffic from 9 IoT devices, both normal and after infection with the Mirai and BASHLITE (gafgyt)
botnets, with 115 features per row and 7,062,606 rows in total.

## Official UCI download

This is the way I did it. Download the zip (around 1.7 GB) from
https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot and unzip it
into `data/nbaiot/`. You will get one folder per device, for example
`data/nbaiot/Danmini_Doorbell/`.

Inside every device folder there are two `.rar` files, and you have to extract each one into
its own folder. On Windows with 7-Zip, right click the file and choose "7-Zip" and then
"Extract to gafgyt_attacks\". If you extract both into the same place, one `scan.csv` will
overwrite the other, because both archives have a file with that name. Afterwards a device
folder should look like this.

```
data/nbaiot/Danmini_Doorbell/
  benign_traffic.csv
  gafgyt_attacks/   combo.csv, junk.csv, scan.csv, tcp.csv, udp.csv
  mirai_attacks/    ack.csv, scan.csv, syn.csv, udp.csv, udpplain.csv
```

Devices 3 (Ennio_Doorbell) and 7 (Samsung_SNH_1011_N_Webcam) have no Mirai data, so they only
have the gafgyt folder. Once everything is extracted you can delete the `.rar` files to free
some space.

## If you already have the flat files

Some copies of the dataset come as 89 files named like `1.benign.csv`, `1.gafgyt.combo.csv`,
`1.mirai.ack.csv` up to `9.mirai.udpplain.csv`. You can put all of them directly into
`data/nbaiot/`, since the code finds both layouts on its own.

## Checking that it worked

```bash
python scripts/run_experiment.py --quick
```

The first lines of the output tell you how many files were found, and it should say 89. On the
very first run the code counts the rows of every file once and saves the counts in
`data/nbaiot/.row_counts.json`, so the next runs start faster.
