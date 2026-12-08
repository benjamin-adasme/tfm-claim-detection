USER_TEMPLATE = """
{few_shot_examples}

**CLASSIFY THE NEXT CLAIM:**

Claim:
{claim}

Evidence:
{evidence}

Return your answer using the required format.
"""