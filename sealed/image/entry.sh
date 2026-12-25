#!/bin/sh
# Fresh private home in memory, then wait. The tool server is started per session with docker exec.
mkdir -p "$HOME/mpl" "$HOME/yolo"
mkdir -p "$HOME/gimp"; ln -sfn /opt/gimp/plug-ins "$HOME/gimp/plug-ins"      # programs cannot run from /tmp, so GIMP finds its plug-in here
for d in gradients brushes dynamics patterns palettes tool-presets fonts tmp scripts themes icons curves levels environ interpreters modules templates internal-data backups CrashLog; do mkdir -p "$HOME/gimp/$d"; done
touch /tmp/ready
exec sleep infinity
