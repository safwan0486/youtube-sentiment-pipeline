"""Shared code used by BOTH offline training and the Spark streaming job.

Keeping text cleaning and label handling in one module means training and
inference can never drift apart.
"""
