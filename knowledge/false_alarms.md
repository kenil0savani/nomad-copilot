# Common reasons for false alarms

## New devices and concept drift
When a new device joins the network, its normal traffic was never seen in training, so the anomaly
detector can alarm on ordinary behaviour. Alarms on a recently added device, with packet rates and
sizes close to that device's own recent history, are often false alarms. The detector needs time to
learn the new device.

## Weak and short alarms
An alert with a score only a little above the threshold, few alarmed rows, and no clear change in
packet rates or sizes compared with the device's own recent traffic is often normal noise. If a
second, independent detector does not agree, a false alarm becomes even more likely.

## Normal mode changes
IoT devices change their behaviour from time to time, for example a firmware update, a camera that
starts or stops streaming, or a cloud reconnect. These look unusual for a while but stay close to
patterns the device has shown before. They do not raise packet counts by a hundred times or more,
so an extreme rise in packet rate is not explained by a normal mode change. Long blocks of such
traffic can trigger many alarms on one device.
