import sherpa_onnx
from pathlib import Path
import os, sys, glob

__all__ = [
    'assert_file_exists', 'get_args', 'create_recognizer'
]

def assert_file_exists(filename: str):
    assert Path(filename).is_file(), (
        f"{filename} does not exist!\n"
        "Please refer to https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html to download it"
    )


def get_args():
    class Args:
        # 这里的路径将被 create_recognizer 内部自动解析覆盖
        tokens = "models/tokens.txt"
        encoder = "models/encoder-epoch-99-avg-1.onnx"
        decoder = "models/decoder-epoch-99-avg-1.onnx"
        joiner = "models/joiner-epoch-99-avg-1.onnx"
        decoding_method = "greedy_search"
        provider = "cpu"
        hotwords_file = ""
        hotwords_score = 1.5
        blank_penalty = 0.0
        hr_dict_dir = ""
        hr_lexicon = ""
        hr_rule_fsts = ""
    return Args()

def _base_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(__file__)

def _search_dirs():
    b = _base_dir()
    dirs = [os.path.join(b, 'models'), b]
    if not getattr(sys, 'frozen', False):
        src = os.path.dirname(__file__)
        dirs.extend([os.path.join(src, 'models'), src])
    # 去重
    uniq = []
    seen = set()
    for d in dirs:
        if d not in seen:
            uniq.append(d)
            seen.add(d)
    return uniq

def _find_first(patterns):
    for d in _search_dirs():
        if not os.path.isdir(d):
            continue
        for pat in patterns:
            hits = glob.glob(os.path.join(d, pat))
            if hits:
                return hits[0]
    return None

def _debug_list_models():
    try:
        for d in _search_dirs():
            if os.path.isdir(d):
                print('[models candidate]', d, '=>', os.listdir(d))
            else:
                print('[models missing]', d)
    except Exception:
        pass


def create_recognizer(args):
    """自动搜索并加载模型。优先 exe 同级 models/ 目录，其次 exe 根，开发模式下回退源码目录。

    支持文件命名：
      encoder-epoch-*.onnx / encoder*.onnx
      decoder-epoch-*.onnx / decoder*.onnx
      joiner-epoch-*.onnx  / joiner*.onnx
      tokens.txt
    """
    _debug_list_models()
    encoder = _find_first(['encoder-epoch-*.onnx', 'encoder*.onnx'])
    decoder = _find_first(['decoder-epoch-*.onnx', 'decoder*.onnx'])
    joiner  = _find_first(['joiner-epoch-*.onnx',  'joiner*.onnx'])
    tokens  = _find_first(['tokens.txt'])

    missing = [n for n,v in [('encoder',encoder),('decoder',decoder),('joiner',joiner),('tokens',tokens)] if not v]
    if missing:
        raise FileNotFoundError(
            '缺少模型文件: {}\n请将相关 onnx 与 tokens.txt 放置于 exe 同级 models/ 目录或其同级目录。'.format(missing)
        )

    print('[using models]', encoder, decoder, joiner, tokens)

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=tokens,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        num_threads=1,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
        # 调整为更合理的端点参数
        rule1_min_trailing_silence=1.2,
        rule2_min_trailing_silence=0.8,
        rule3_min_utterance_length=10.0,
        decoding_method=args.decoding_method,
        provider=args.provider,
        hotwords_file=args.hotwords_file,
        hotwords_score=args.hotwords_score,
        blank_penalty=args.blank_penalty,
        hr_dict_dir=args.hr_dict_dir,
        hr_rule_fsts=args.hr_rule_fsts,
        hr_lexicon=args.hr_lexicon,
    )
    return recognizer
