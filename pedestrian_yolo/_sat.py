import sys; sys.path.insert(0,'.')
import numpy as np
from src.data.gt import load_gt, load_predictions, load_split, preds_to_arrays
from src.eval.metrics import mr_fppi_curve, compute_prf, compute_ap
from src.eval.matching import match_dataset

gt_all = load_gt('.')
FPPI_REF = np.logspace(np.log10(1e-2), np.log10(1e0), 9)

print('=== 低误报工作点下的漏检率（5 折合并）===')
print(f"{'FPPI':>8}{'每图误检':>10}{'漏检率 MR':>12}")
all_f, all_m = [], []
for fold in range(1,6):
    c = load_predictions(f'runs/preds/fold{fold}_test_b0_zeroshot.json')
    stems = load_split('.', fold, 'test')
    det = preds_to_arrays(c['images'],'post')
    gt = {s:{'boxes':gt_all[s]['boxes']} for s in stems}
    mr = mr_fppi_curve(gt, det, iou_thr=0.5)
    all_f.append(mr['mr_at_fppi'])
    # 每折的对数平均
for f in FPPI_REF:
    mrs=[]
    for fold in range(1,6):
        c = load_predictions(f'runs/preds/fold{fold}_test_b0_zeroshot.json')
        stems = load_split('.', fold, 'test')
        det = preds_to_arrays(c['images'],'post')
        gt = {s:{'boxes':gt_all[s]['boxes']} for s in stems}
        mr = mr_fppi_curve(gt, det, iou_thr=0.5)
        mrs.append(np.interp(f, FPPI_REF, mr['mr_at_fppi']))
    print(f"{f:8.3f}{f:10.2f}{np.mean(mrs)*100:11.1f}%")

print('\n=== 严格 IoU 下的漏检（5 折合并，conf=0.25）===')
print(f"{'IoU':>6}{'GT':>6}{'TP':>6}{'FN':>6}{'漏检率':>9}{'AP':>9}")
for t in [0.5,0.75,0.8,0.9]:
    tot_gt=tot_tp=0; aps=[]
    for fold in range(1,6):
        c = load_predictions(f'runs/preds/fold{fold}_test_b0_zeroshot.json')
        stems = load_split('.', fold, 'test')
        det = preds_to_arrays(c['images'],'post')
        gt = {s:{'boxes':gt_all[s]['boxes']} for s in stems}
        r = compute_prf(gt, det, iou_thr=t, conf_thr=0.25)
        tot_gt += r['n_gt']; tot_tp += r['tp']
        aps.append(compute_ap(gt, det, iou_thr=t))
    fn = tot_gt-tot_tp
    print(f"{t:6.2f}{tot_gt:6d}{tot_tp:6d}{fn:6d}{fn/tot_gt*100:8.1f}%{np.mean(aps):9.4f}")

print('\n=== TP 的定位质量分布（5 折合并, IoU=0.5 匹配）===')
ious=[]
for fold in range(1,6):
    c = load_predictions(f'runs/preds/fold{fold}_test_b0_zeroshot.json')
    stems = load_split('.', fold, 'test')
    det = preds_to_arrays(c['images'],'post')
    gt = {s:{'boxes':gt_all[s]['boxes']} for s in stems}
    m = match_dataset(gt, det, iou_thr=0.5)
    for s,mm in m.items():
        d=det[s]; keep=d['scores']>=0.25
        tp=mm['det_tp'][keep]; best=mm['det_best_iou'][keep]
        ious.extend(best[tp].tolist())
ious=np.array(ious)
print(f"TP 数 {len(ious)}  IoU min={ious.min():.3f} p25={np.percentile(ious,25):.3f} "
      f"p50={np.percentile(ious,50):.3f} p75={np.percentile(ious,75):.3f} max={ious.max():.3f}")
print(f"  IoU>=0.9 占比 {(ious>=0.9).mean()*100:.1f}%   >=0.95 {(ious>=0.95).mean()*100:.1f}%")
