#Optimizing router placement Robot

Motivation
Reliable indoor Wi-Fi is critical to modern homes, yet home router placement still relies on trial-and-error guesswork or tedious manual walkarounds with basic smartphone signal meters. Existing consumer Wi-Fi tools suffer from three core limitations:

Lack of Spatial Intelligence: Standard signal apps output raw, non-spatial signal readings (dBm) without tying measurements to an accurate 2D room layout or physical obstructions.
Unaccounted RF Attenuation: Indoor wireless signals degrade sharply around structural walls, metallic appliances, entertainment centers, and heavy furniture. Without mapping physical obstacles alongside RF strength, users cannot see why dead zones occur.
The Inverse Placement Problem: Measuring signal strength around an existing router only maps coverage for its current location—it does not identify where the router should be moved without repeatedly relocating hardware and re-surveying the space. 

## Offline Wi-Fi heatmaps

From the repository root, install the plotting dependencies and try the synthetic example.

```sh
python -m pip install numpy matplotlib
python host_laptop/plot_heatmap.py examples/synthetic_heatmap_log.csv --synthetic --output wifi_heatmap.png
```

For a real survey, copy the host's `heatmap_log.csv` after the run and use it in place
of the example. Remove `--synthetic` and set `--width` and `--height` to the
calibrated room dimensions in meters if they differ from 3.0 × 2.8 m.

The PNG shows an interpolated RSSI map for each receiver zone, with a shared dBm
scale, measured locations, and up to three ranked router candidates for mobile-AP surveys.
Only in-bound survey measurements are used. The CSV does not store a complete
obstacle map, so offline rankings use the room boundary and can differ from
the live rankings.

For the current fixed-router survey (`home_router` RSSI), export the coverage
map and logged trajectory together:

```sh
python host_laptop/plot_heatmap.py host_laptop/heatmap_log.csv --output coverage.png --trajectory-output trajectory.png
```

A fixed-router survey maps receiver positions. It does not establish the optimal
transmitter location, so candidate markers are omitted for this log. The trajectory
shows both in-bound and out-of-bound pose estimates, including the final navigation phase.
