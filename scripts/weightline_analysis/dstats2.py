import json,numpy as np,pickle,collections as C,sys,io
sys.path.insert(0,'/mnt/user-data/outputs')
from grasp_planner.weightline import pivot_offset
U='/mnt/user-data/uploads/'
reg=pickle.load(open('reg2.pkl','rb'));info=pickle.load(open('com.pkl','rb'))
type_of={'Pliers_001':'Pliers','Pliers_002':'Pliers','Rachet_001':'Rachet','Screwdriver_001':'Screwdriver'}
rec=np.load('/tmp/reconstruction.npz');g=-rec['plane'][:3]/np.linalg.norm(rec['plane'][:3])
rows=json.load(open(U+'all_candidates.json'))
GATES=['data_alignment','hardware_geometry','kinematics','contact_geometry','self_collision','target_body','environment','approach','closure','filter_policy']
ff=lambda r:next((k for k in GATES if r['checks'][k]['status']!='PASS'),'none')
com={i:reg[i]['R']@info[t]['voxel']+reg[i]['t'] for i,t in type_of.items()}
rad={i:float(np.linalg.norm(info[t]['voxel']-info[t]['signed'])) for i,t in type_of.items()}
out=[]
for r in rows:
    i=r['object_instance'];c=np.array(r['contacts_world_m']);p=pivot_offset(c,com[i],g,rad[i])
    out.append(dict(inst=i,hw=r['hardware'],st=r['status'],ff=ff(r),ver=r.get('contact_basis')=='opt6_bilateral_OEM_pad_contact_verified',
        w=float(np.linalg.norm(c[0]-c[1]))*1e3,**{k:(v*1e3 if k.endswith('_m') else v) for k,v in p.items()}))
pickle.dump(out,open('d2.pkl','wb'))
q=lambda a,p:float(np.percentile(a,p))
print('lever = horizontal distance COM -> vertical line through contact midpoint [mm]')
print('%-16s %-5s %5s %8s %6s %6s | frac lever<=10  <=20  <=30 | x_excess med | twist d med'%('object','set','n','med','p10','p90'))
for inst in type_of:
    for lab,sel in (('all',lambda x:True),('PASS',lambda x:x['st']=='PASS')):
        a=[x for x in out if x['inst']==inst and sel(x)];l=np.array([x['lever_m'] for x in a])
        print('%-16s %-5s %5d %8.1f %6.1f %6.1f | %6.3f %6.3f %6.3f | %8.1f | %8.1f'%(inst,lab,len(a),np.median(l),q(l,10),q(l,90),(l<=10).mean(),(l<=20).mean(),(l<=30).mean(),np.median([x['x_excess_m'] for x in a]),np.median([x['d_m'] for x in a])))
print('\nPASS, lever by gripper (median / max mm):')
for hw in ('OnRobot_2FG7','OnRobot_RG2','OnRobot_RG6'):
    print(' ',hw,{i:(round(float(np.median([x['lever_m'] for x in out if x['inst']==i and x['hw']==hw and x['st']=='PASS'])),1),round(max(x['lever_m'] for x in out if x['inst']==i and x['hw']==hw and x['st']=='PASS'),1)) for i in type_of if any(x['inst']==i and x['hw']==hw and x['st']=='PASS' for x in out)})
print('\nCandidates with lever<=15 mm: count / PASS / first failing gate of the rejected')
for inst in type_of:
    a=[x for x in out if x['inst']==inst and x['lever_m']<=15]
    print(' %-16s n=%4d (of 1800) PASS=%3d  %s'%(inst,len(a),sum(x['st']=='PASS' for x in a),dict(C.Counter(x['ff'] for x in a if x['st']!='PASS'))))
print('\nPASS verified-contact vs nominal, lever median:',{k:round(float(np.median([x['lever_m'] for x in out if x['st']=='PASS' and x['ver']==k])),1) for k in (True,False)})
tot=[x for x in out if x['st']=='PASS'];print('PASS total',len(tot),' lever<=15: %.3f  <=30: %.3f ; all 7200 lever<=15: %.3f'%(np.mean([x['lever_m']<=15 for x in tot]),np.mean([x['lever_m']<=30 for x in tot]),np.mean([x['lever_m']<=15 for x in out])))
