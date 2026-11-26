from ast import main
import json


train_split = []
with open('data/interim/train.jsonl', 'r') as file:
    for line in file:
        train_split.append(json.loads(line))


def main():
    grupo_prueba = train_split[0:9]
    print(len(grupo_prueba))

if __name__ == '__main__':
    main()
