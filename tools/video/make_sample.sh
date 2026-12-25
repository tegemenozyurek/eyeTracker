#!/bin/sh
# Cuts web/sample/drive.mp4, the "sample drive", from three Pexels clips by Ketut Subiyanto (one actor, one set):
#   4588462  awake, looking ahead      https://www.pexels.com/video/bald-man-thinking-4588462/
#   4588464  yawns, eyes shut          https://www.pexels.com/video/a-man-covering-his-mouth-while-yawning-4588464/
#   4588477  eyes shut for 9 s         https://www.pexels.com/video/a-man-with-his-eyes-closed-4588477/
# Pexels license: free to use and edit, no attribution needed (credited anyway).
# Usage: tools/video/make_sample.sh <folder with 4588462.mp4, 4588464.mp4, 4588477.mp4 in 1080p>
set -e
in="$1"; out="$(dirname "$0")/../../web/sample/drive.mp4"
look="crop=1440:810:200:30,scale=1280:720,setsar=1,fps=25,eq=gamma=1.4:saturation=1.05"
mkdir -p "$(dirname "$out")"
ffmpeg -v error -y -i "$in/4588462.mp4" -i "$in/4588464.mp4" -i "$in/4588477.mp4" -filter_complex "
  [0:v]split=3[a0][a1][a2];
  [a0]trim=0:3.9,setpts=PTS-STARTPTS,$look[p0];
  [a1]trim=9.6:18.1,setpts=PTS-STARTPTS,$look[p1];
  [1:v]trim=0:8.76,setpts=PTS-STARTPTS,$look[p2];
  [2:v]trim=0:9.0,setpts=PTS-STARTPTS,$look[p3];
  [a2]trim=12.4:18.1,setpts=PTS-STARTPTS,$look[p4];
  [p0][p1][p2][p3][p4]concat=n=5:v=1:a=0[v]" -map "[v]" -an -c:v libx264 -preset slow -crf 25 -pix_fmt yuv420p -movflags +faststart "$out"
