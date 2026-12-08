"""M4: the duplicate funnel.

Recall-first blocking narrows thousands of issues to a few dozen candidates (S2);
precision-first scoring decides which of those are actually duplicates. The two halves
have opposite objectives on purpose, and the threshold between them is set by what a
false merge costs a maintainer rather than by what maximizes F1.
"""
