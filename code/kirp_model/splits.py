

from typing import List, Dict


def nested_loto_folds(topics: List[str]) -> List[Dict]:
    
    test_topics = sorted(set(topics))
    folds: List[Dict] = []
    for test_topic in test_topics:
        others = [t for t in test_topics if t != test_topic]
        inner: List[Dict] = []
        for val_topic in others:
            train_idx = [i for i, tp in enumerate(topics)
                         if tp in others and tp != val_topic]
            val_idx = [i for i, tp in enumerate(topics) if tp == val_topic]
            test_idx = [i for i, tp in enumerate(topics) if tp == test_topic]
            inner.append({"val_topic": val_topic,
                          "train_idx": train_idx,
                          "val_idx": val_idx,
                          "test_idx": test_idx})
        folds.append({"test_topic": test_topic, "inner": inner})
    return folds
