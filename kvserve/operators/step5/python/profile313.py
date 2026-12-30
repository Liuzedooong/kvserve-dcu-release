"""Preselected masks for the Step5 MixHQ 2/3-level path. Never switch to sign-only coding."""
def mask(rows,profile):
    if len(rows)!=92 or any(len(set(r))!=2 or min(r)<0 or max(r)>3 for r in rows):
        raise ValueError("mask does not match Step5")
    if profile=='standard':return rows
    if profile not in ('one','window'):raise ValueError(profile)
    # Balance work in each PP stage. Keep only heads previously marked high.
    # Layer types have distinct transmitted row counts.
    chosen=[None]*92
    for off in (0,46):
        cost=[0]*4
        for j in sorted(range(off,off+46),key=lambda n:0 if n%4==3 else 1):
            h=min(rows[j],key=lambda k:(cost[k],k))
            pick=[h] if profile=='one' or j%4!=3 else rows[j]
            for k in pick:cost[k]+=64 if j%4==3 else 9
            chosen[j]=pick
    return chosen
