# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session splits of the two evaluation protocols (Sect. 4.1, Table 1 of the paper).

The released data contain 81 one-minute sessions in directories named obj<k>_<session>_...;
obj<k> is the subject identifier (Subjects 1-10).

Protocol 1 (session split, the split of the released RFcardi model):
    train sessions 11-79, validation 80-81, test 1-10.
Protocol 2 (subject split): five folds, each holding out two subjects (1-2, 3-4, ...,
    9-10); the two highest-numbered remaining sessions are the validation set.
"""
import os
import re
from collections import defaultdict


def scan_subjects(data_root):
    """{'obj1': [1, 2, ...], ...} from the session directory names."""
    groups = defaultdict(list)
    for d in os.listdir(data_root):
        m = re.match(r"(obj\d+)_(\d+)_", d)
        if m:
            groups[m.group(1)].append(int(m.group(2)))
    if not groups:
        raise FileNotFoundError(f"no obj<k>_<session>_ directories under {data_root}")
    return {k: sorted(v) for k, v in groups.items()}


def protocol1():
    return [{"name": "p1", "train": list(range(11, 80)), "val": [80, 81],
             "test": list(range(1, 11)), "test_subjects": None}]


def protocol2(groups):
    subjects = sorted(groups, key=lambda s: int(s[3:]))
    sessions = lambda subs: [x for s in subs for x in groups[s]]
    folds = []
    for i in range(0, len(subjects), 2):
        test = subjects[i:i + 2]
        train = sorted(sessions([s for s in subjects if s not in test]))
        folds.append({"name": f"f{i // 2}", "train": train[:-2], "val": train[-2:],
                      "test": sorted(sessions(test)), "test_subjects": test})
    return folds


def get_folds(protocol, data_root):
    if protocol == "p1":
        return protocol1()
    if protocol == "p2":
        return protocol2(scan_subjects(data_root))
    raise ValueError(f"unknown protocol {protocol!r} (use p1 or p2)")
