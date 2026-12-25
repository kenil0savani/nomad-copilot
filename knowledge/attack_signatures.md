# How each attack type tends to look in the traffic statistics

## Scan signature
A scanning device contacts many different addresses or ports. Each packet is small, and most
connections get only one or two packets, so socket level packet counts stay small while the device
sends many packets overall. Many rows look like the first packet of a new connection, which shows as
a huge time gap (jitter) value. Category: scan.

## TCP flood signature (SYN, ACK, TCP)
A TCP flood sends a very high rate of small TCP packets, often to one target. Packet counts in short
windows (0.1 s to 10 s) rise far above normal, and packet sizes become very regular, so the size
variation drops. Category: tcp_flood.

## UDP flood signature
A UDP flood sends a high rate of UDP packets to a target, sometimes with fixed size payloads. If the
source port changes for each packet, every row looks like a new tiny connection with one packet, a
small size and a huge jitter value. Such rows can look like normal connection starts, so detectors
can miss or only weakly score UDP floods. Category: udp_flood.

## Junk and combo signature
Junk traffic is a stream of packets with random content sent to a target, so packet sizes and
contents vary more than in normal device traffic. Combo mixes junk sending with opening many
connections to one target IP and port. Both raise packet counts on one connection. Combo usually
also shows many new connections. Categories: junk, combo.
