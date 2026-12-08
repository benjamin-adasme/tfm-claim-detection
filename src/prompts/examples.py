import collections
import json
import random
from pathlib import Path


def build_fewshot_examples(train_path, out_dir = "data/experiments", k = 1, seed = 42):

    train_file = Path(train_path)

    with open(train_file, 'r', encoding="utf-8") as f:
        source = json.load(f)

    rng = random.Random(seed)

    by_label = collections.defaultdict(list)

    for x in source:
        by_label[x["label"]].append(x)

    examples = {}

    for code, (label, xs) in zip(
            ["A", "B", "C", "D"],
            by_label.items()
        ):
        
        examples[code] = rng.sample(xs, k)


        
    few_shot_examples = [
        "**EXAMPLES**"
    ]
    
    for code in examples: 
        for content in examples[code]:
        
            text = [
                f"Claim: {content['claim']}"
                ]

            for idx, qa in enumerate(content['questions']):
                text.append(
                    f"Question {idx+1}: {qa['question']}\n"
                    f"Answer: {qa['answers'][0]['answer']}"
                    )
        
            text.append(f"Classification: {code}")

            few_shot_examples.append("\n".join(text))

    few_shot_prompt = "\n\n".join(few_shot_examples)

    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "few_shot_examples.txt", "w", encoding="utf-8") as f:
        f.write(few_shot_prompt)

    with open(output_path / "few_shot_examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    return few_shot_prompt

def load_fewshot_prompt(examples_path):
    ex_path = Path(examples_path)

    with open(ex_path, 'r') as f:
        few_shot_prompt = f.read()
    
    return few_shot_prompt
