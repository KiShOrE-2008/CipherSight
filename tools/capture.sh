#!/usr/bin/env bash
# Record one labelled capture session for the custom dataset.
#
#   tools/capture.sh <category> <app> <vpn|nonvpn> [minutes] [interface]
#   tools/capture.sh streaming youtube nonvpn 10
#
# Saves data/custom/<category>_<app>_<vpn|nonvpn>_<nn>.pcap with the next free
# number, and appends a row to data/custom/sessions.csv (date, network, notes)
# for the report. Before starting: close every other app and browser tab, and
# use only the one app being recorded. Capture only your own device.
set -euo pipefail

CATS="email chat streaming file_transfer voip p2p"
usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

[[ $# -ge 3 ]] || usage
cat_="$1"; app="$(echo "$2" | tr 'A-Z -' 'a-z__')"; vpn="$3"
minutes="${4:-10}"; iface="${5:-$(ip route show default | awk '{print $5; exit}')}"

[[ " $CATS " == *" $cat_ "* ]] || { echo "category must be one of: $CATS"; exit 1; }
[[ "$vpn" == vpn || "$vpn" == nonvpn ]] || { echo "third argument must be vpn or nonvpn"; exit 1; }
[[ "$app" =~ ^[a-z0-9]+$ ]] || { echo "app name: letters and digits only (e.g. whatsapp)"; exit 1; }

dir="$(cd "$(dirname "$0")/.." && pwd)/data/custom"
mkdir -p "$dir"
n=1
while [[ -e "$dir/$(printf '%s_%s_%s_%02d.pcap' "$cat_" "$app" "$vpn" "$n")" ]]; do n=$((n + 1)); done
file="$dir/$(printf '%s_%s_%s_%02d.pcap' "$cat_" "$app" "$vpn" "$n")"

ssid="$(nmcli -t -f active,ssid dev wifi 2>/dev/null | awk -F: '$1=="yes"{print $2; exit}')"
read -r -p "Network label for the log (e.g. home-wifi, hostel, hotspot) [${ssid:-unknown}]: " net
net="${net:-${ssid:-unknown}}"
read -r -p "Notes (optional, e.g. 'Hotstar 1080p, cricket'): " notes

echo
echo "Recording $(basename "$file") on $iface for $minutes min."
echo "Start using ONLY $app now. Press Ctrl+C to stop early."
start="$(date '+%Y-%m-%d %H:%M')"
# Header-only capture is enough: the pipeline never reads payload.
tshark -i "$iface" -f "tcp or udp" -s 128 -F pcap -a "duration:$((minutes * 60))" -w "$file" -q || true

pkts="$(capinfos -c -M "$file" 2>/dev/null | awk -F: '/Number of packets/{gsub(/ /,"",$2); print $2}')"
[[ -f "$dir/sessions.csv" ]] || echo "file,category,app,vpn,start,minutes,interface,network,packets,notes" > "$dir/sessions.csv"
echo "$(basename "$file"),$cat_,$app,$vpn,$start,$minutes,$iface,\"$net\",${pkts:-?},\"$notes\"" >> "$dir/sessions.csv"
echo "Saved $file (${pkts:-?} packets)."
