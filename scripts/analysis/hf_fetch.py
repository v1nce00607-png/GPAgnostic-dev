"""Download only the files the grasp planner loader needs, for the given scenes, from the public HF dataset."""
import json,sys,urllib.request,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
REPO='KarolyArmin/Hand_tools';dest=Path(sys.argv[1]);scenes=sys.argv[2:]
meta=json.load(urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}'))
keep=('camera.json','reconstruction/metric_alignment/','reconstruction/mvs_filtered_metric.ply','objects/stl/','images/','depth_maps/',
      'sam6d_scene/annotations.json','sam6d_scene/scene_manifest.json','sam6d_scene/masks/')
files=[s['rfilename'] for s in meta['siblings'] if s['rfilename'].split('/')[0] in scenes and s['rfilename'].split('/',1)[1].startswith(keep)]
def get(f):
    out=dest/f
    if out.exists() and out.stat().st_size>0:return 0
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(out.suffix+'.part')
    urllib.request.urlretrieve(f'https://huggingface.co/datasets/{REPO}/resolve/{meta["sha"]}/{f}',tmp);os.replace(tmp,out);return 1
with ThreadPoolExecutor(8) as ex:n=sum(ex.map(get,files))
print('sha',meta['sha'],'files',len(files),'downloaded',n,'per scene',{s:sum(f.startswith(s+'/') for f in files) for s in scenes})
