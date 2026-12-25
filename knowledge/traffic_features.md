# The N-BaIoT traffic features

## What the features measure
N-BaIoT gives 115 statistics for each packet, computed over decaying time windows of about 0.1 s,
0.5 s, 1.5 s, 10 s and 1 minute. "weight" is roughly the number of recent packets, "mean" and
"std" describe packet sizes, and "jitter" is the time gap between packets. The statistics exist at
four levels. They cover all traffic sent by the device, traffic from its IP, one source to
destination connection, and one socket (IP and port pair).

## Reading packet rate changes
Normal IoT devices usually send a small and steady number of packets. A rise of ten times or more in
the short window packet counts means a burst or a flood. A rise of a hundred times or more, together
with many packets on one connection, is a strong sign of a flood attack, not normal behaviour. A rise only in the 1 minute window with no
change in short windows is more likely a slow change of normal behaviour, for example a camera that
starts a video stream.
