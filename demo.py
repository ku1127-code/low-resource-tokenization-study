import json
from bpe_study import fertility_stats, learn_bpe

TRAIN_EN = (
    'the model learns clear data patterns from small clean text samples '
    'the system reads simple words and learns general rules from data '
) * 6

# Agglutinative-style synthetic evaluation words (prefix-root-suffix structure, inspired by Bantu morphology)
EVAL_AGGL = [
    'umunyeshuri', 'abanyeshuri', 'ubumenyi', 'ikoranabuhanga', 'amashuri',
    'kwigisha', 'ubushakashatsi', 'imibare', 'ibisubizo', 'amasomo',
    'gukoresha', 'kwandika', 'gusoma', 'uburezi', 'iterambere', 'ikigo',
]
EVAL_EN = [
    'student', 'students', 'knowledge', 'technology', 'schools',
    'teaching', 'research', 'numbers', 'answers', 'lessons',
    'using', 'writing', 'reading', 'education', 'progress', 'center',
]

def main():
    out = []
    for merges_n in (0, 10, 25, 50, 80):
        merges = learn_bpe(TRAIN_EN.split(), merges_n)
        out.append({
            'merges': merges_n,
            'english': fertility_stats(EVAL_EN, merges),
            'kinyarwanda_sample': fertility_stats(EVAL_AGGL, merges),
        })
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
