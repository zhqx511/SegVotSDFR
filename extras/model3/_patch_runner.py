from pathlib import Path
root = Path("/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207/code")
src = (root / "run_882_batch.py").read_text()
# retarget OUT
src = src.replace(
    "OUT = Path('/data/zhengquanxin/t279u_v71_new_mbz3_vote2_20261207')",
    "OUT = Path('/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207') / ('combo_' + COMBO)",
)
# inject COMBO + NAMED before PACK
inject = '''
COMBO = __import__("os").environ.get("T295_COMBO", "ABC")
NAMED = {
    "ABC": ("sax2d", "sax3d", "lax2d"),
    "ABD": ("sax2d", "sax3d", "lax3d"),
    "ACD": ("sax2d", "lax2d", "lax3d"),
    "BCD": ("sax3d", "lax2d", "lax3d"),
}
'''
src = src.replace(
    "ROOT = Path(__file__).resolve().parent\nOUT = Path('/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207') / ('combo_' + COMBO)",
    "ROOT = Path(__file__).resolve().parent\n" + inject + "OUT = Path('/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207') / ('combo_' + COMBO)",
)
# replace export_masks body marker: from def export_masks to return paths before run_case
old_start = "def export_masks(npz, ref, out_dir):"
old_end = "def run_case(case_id, organ, dataset):"
i0 = src.find(old_start)
i1 = src.find(old_end)
if i0 < 0 or i1 < 0:
    raise SystemExit("markers not found %s %s" % (i0, i1))
new_export = '''def export_masks(npz, ref, out_dir):
    """Export subset-voted nested masks from new_mbz3 branch keys for T295_COMBO."""
    z=np.load(npz); shape=ref.array.shape; paths={}
    names = NAMED[COMBO]
    acc = None
    for n in names:
        if n not in z.files:
            raise RuntimeError("missing branch %s in %s" % (n, npz))
        m = align_mask(z[n], shape).astype(np.uint8)
        acc = m if acc is None else (acc + m)
    K = len(names)
    arrs = {
        1: (acc >= 1),
        2: (acc >= 2) if K >= 2 else np.zeros(shape, bool),
        3: (acc >= 3) if K >= 3 else np.zeros(shape, bool),
    }
    if not arrs[1].any() or not arrs[2].any() or not arrs[3].any():
        raise RuntimeError("empty ge after subset vote combo=%s sums=%s" % (COMBO, (int(arrs[1].sum()), int(arrs[2].sum()), int(arrs[3].sum()))))
    for name,i in (("ge1",1),("ge2",2),("ge3",3)):
        p=out_dir/("%s.nii.gz" % name)
        write(p, arrs[i].astype(np.uint16), ref)
        paths[name]=p
    p_v2=out_dir/"vote2_subset.nii.gz"
    write(p_v2, arrs[2].astype(np.uint16), ref)
    paths["vote2_official"]=p_v2
    g1,g2,g3=arrs[1],arrs[2],arrs[3]
    if np.any(g3&~g2) or np.any(g2&~g1):
        raise RuntimeError("not nested after subset export combo=%s" % COMBO)
    paths["vols"]=dict(ge1=int(g1.sum()), ge2=int(g2.sum()), ge3=int(g3.sum()),
                       export_axis_fix="square_force_transpose" if shape[0]==shape[2] else "standard",
                       image_shape=list(shape), combo=COMBO, branches=list(names))
    return paths

'''
src = src[:i0] + new_export + src[i1:]
# meta strings
src = src.replace("input_coarse':'Vote2(ge2)'", "input_coarse':'subset_Vote2(ge2)'")
src = src.replace("'input_ge1':'VoteUnion(ge1)','input_ge2':'Vote2(ge2)','input_ge3':'official_ge3'",
                  "'input_ge1':'subset_VoteUnion(ge1)','input_ge2':'subset_Vote2(ge2)','input_ge3':'subset_ge3','combo':COMBO")
src = src.replace("export_ge_fix':'t279u_square_transpose'", "export_ge_fix':'t295u_subset_vote_square_transpose'")
# fail fallback: on fail, still try to score Vote2 as refined
# leave as-is; summarizer will apply Vote2 fallback
# workers note in print
src = src.replace("INPUT: refine --ge2 = Vote2(ge2)", "INPUT: refine --ge2 = subset Vote2(ge2) combo="+ "'+COMBO+'")
# fix botched replace - do properly
src = src.replace("INPUT: refine --ge2 = subset Vote2(ge2) combo="+ "'+COMBO+'", 
                  "INPUT: refine --ge2 = subset Vote2(ge2) combo=%s' % COMBO + '")
# Actually fix print line more carefully
src = src.replace(
    "print('INPUT: refine --ge2 = Vote2(ge2); --ge1=VoteUnion; --ge3=ge3; LiTS gt=[1]; square transpose fix', flush=True)",
    "print('INPUT: subset combo=%s VoteUnion/Vote2/ge3 from new_mbz3 branches; LiTS gt=[1]; square transpose fix' % COMBO, flush=True)",
)
out = root / "run_3model_a6.py"
out.write_text(src)
print("wrote", out, "bytes", out.stat().st_size, "combo_default_line_ok", "NAMED" in src, "subset_Vote2" in src)
