"""Limit order book research utilities.

Two modules, split by why they change:

    lob.data        turning files on disk into trustworthy DataFrames. Changes
                    only if the data FORMAT changes.
    lob.transforms  turning raw rows into things we analyse. Grows as the
                    research moves forward.
"""
