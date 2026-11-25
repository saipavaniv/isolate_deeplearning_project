"""Single source of truth for the Kirby-Bauer train/test split (by plate, fixed seed)."""
import random
def kb_split(pids, train_frac=0.6, seed=7):
    sh = sorted(pids); random.Random(seed).shuffle(sh)
    n = int(train_frac * len(sh))
    return {p: ('train' if i < n else 'test') for i, p in enumerate(sh)}
