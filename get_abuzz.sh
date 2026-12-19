cd /c/Projects/Mosquito-FIzan/data/abuzz
python -I -c "
import json
for name,size,href in json.load(open('to_get.json')): print(name.replace(' ','_'), href)
" | tr -d '\r' | while read f href; do
  curl -sSL --retry 5 -C - -o "$f" "https://datadryad.org$href" && echo "got $f $(stat -c %s "$f")"
done
echo ABUZZ_DL_DONE
