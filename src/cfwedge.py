"""Shared data and measurement code for the CAIL2018 counterfactual-wedge project.

Every notebook imports this module so that the download, the checksums, the locality
keys and the place-name masking are defined once. Nothing here uses sentence outcomes
except `scan_split`, which copies the recorded fields into a metadata table.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = Path("data")


def set_data_dir(path):
    """Point downloads and metadata caches at `path` (normally <repo>/data)."""
    global DATA_DIR
    DATA_DIR = Path(path)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


HF_DATASET = "china-ai-law-challenge/cail2018"
HF_REVISION = "ff3af93149c04e4c768f337783afea0ed31cca3e"   # refs/convert/parquet
SHARDS = {
    "exercise_contest_train": [("default/exercise_contest_train/0000.parquet", "b1b9803f777e484b22034e1c11fc2ae4449341ce0b78a545c3fe994b3394b5f8")],
    "exercise_contest_valid": [("default/exercise_contest_valid/0000.parquet", "f0f1c3136c58dc1d84b540bfbbe290dd5d5cccc17512e8d6ef3b1462f90537df")],
    "exercise_contest_test":  [("default/exercise_contest_test/0000.parquet",  "e077299eeda80a12ee4e529cd1e052101e586d7f239fda8e2782ee5581106350")],
    "first_stage_train": [
        ("default/first_stage_train/0000.parquet", "c16398cf930e462eca9d2dc8fdc312bd0624758db087629444b276181c0cd9e5"),
        ("default/first_stage_train/0001.parquet", "ca0f9f1aadc756e1947fee58335f2417fe90852bba9e84163a1f7183c3ea2039"),
        ("default/first_stage_train/0002.parquet", "5324ce52cab740e0b4ad29338522ed9811aee451c4dfdbd923e48edbc6232e64"),
        ("default/first_stage_train/0003.parquet", "d52d7b3f96df5d7477145af51ae42d0a37b60c89f9b6c2b6bf73f2d94c7ccc44")],
    "first_stage_test": [("default/first_stage_test/0000.parquet", "ec710ad1a45d5b2f9a87499fc07d63836c006415a9a2413c4fd6e8bcfa693cae")],
    "final_test":       [("default/final_test/0000.parquet",       "9874ea0df4835b438fe394cba99efe9d8f65d259f8d8177fc6939bd8f83d073a")],
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(split):
    """Return local paths for a split, downloading and verifying each shard once."""
    paths = []
    for rel, digest in SHARDS[split]:
        local = DATA_DIR / rel
        stamp = local.with_suffix(".verified")
        if not (local.exists() and stamp.exists() and stamp.read_text() == digest):
            if not local.exists():
                from huggingface_hub import hf_hub_download
                hf_hub_download(HF_DATASET, rel, repo_type="dataset", revision=HF_REVISION,
                                local_dir=DATA_DIR)
            got = sha256(local)
            if got != digest:
                raise ValueError(f"Checksum mismatch for {rel}: {got}")
            stamp.write_text(digest)
        paths.append(local)
    return paths


# ---------------------------------------------------------------- measurement
PROC_RE = re.compile(r"^[\s　]*(?:原公诉机关|公诉机关|起诉机关)?[：:，,\s　]*([\u4e00-\u9fa5]{2,20}?)人民检察院")
PREFIX_RE = re.compile(r"^(?:中华人民共和国)")
UNIT_RE = re.compile(r".+?(?:特别行政区|自治区|自治州|自治县|自治旗|新区|垦区|林区|矿区|开发区|地区|省|市(?!区|市$)|州(?![市区县])|盟(?!县)|县(?![市区])|区|旗(?!县))")
ANON_RE = re.compile(r"[某×xX*＊□\d]")
PROVINCE_LEVEL = ("省", "自治区", "特别行政区")
AMT_RE = re.compile(r"(\d+(?:\.\d+)?)(万)?余?元")
GRAM_RE = re.compile(r"(\d+(?:\.\d+)?)余?(千克|公斤|克)")
MITIG_RE = re.compile(r"自首|坦白|认罪|谅解|退赃|退赔|赔偿")
AGGR_RE = re.compile(r"累犯|前科|曾因")
# Text that states or proposes the outcome itself (a source of leakage, flagged for subgroup checks)
RECOMMEND_RE = re.compile(r"建议(?:判处|对被告人|对其|在.{0,6}?判处)|量刑建议")
SENTENCE_WORDS_RE = re.compile(r"免[予于]刑事处罚|单处罚金|缓刑")


def fact_hash(text):
    return int.from_bytes(hashlib.md5(text.strip().encode("utf-8")).digest()[:8], "little", signed=True)


def raw_locality(text):
    """Name of the prosecutor's office that opens the narrative, without '人民检察院'."""
    m = PROC_RE.search(text[:80])
    return m.group(1) if m else None


def locality_units(name):
    """Split an office name into administrative units; None if it does not parse cleanly."""
    if name is None or ANON_RE.search(name):
        return None
    name = PREFIX_RE.sub("", name)
    units = UNIT_RE.findall(name)
    if not units or "".join(units) != name or any(len(u) < 2 for u in units):
        return None
    return units


def canonical_localities(raw_names):
    """Map raw office names to locality keys, qualifying unit names that have several parents."""
    parsed = {n: locality_units(n) for n in raw_names}
    parents = {}
    for units in parsed.values():
        if units and len(units) >= 2 and not units[-2].endswith(PROVINCE_LEVEL):
            parents.setdefault(units[-1], set()).add(units[-2])
    keys = {}
    for n, units in parsed.items():
        if not units:
            keys[n] = None
            continue
        last = units[-1]
        if len(parents.get(last, ())) <= 1:
            keys[n] = last
        elif len(units) >= 2 and not units[-2].endswith(PROVINCE_LEVEL):
            keys[n] = units[-2] + last
        else:
            keys[n] = None
    return keys


def stable_bit(text, salt):
    """Deterministic 0/1 assignment from a string, used for folds and planted treatment."""
    return int(hashlib.md5((salt + text).encode("utf-8")).hexdigest(), 16) % 2


def max_amount(text):
    vals = [float(a) * (1e4 if w else 1.0) for a, w in AMT_RE.findall(text)]
    return max(vals) if vals else 0.0


def max_grams(text):
    vals = [float(a) * (1000.0 if u in ("千克", "公斤") else 1.0) for a, u in GRAM_RE.findall(text)]
    return max(vals) if vals else 0.0


# ---------------------------------------------------------------- metadata pass
FIELDS = ["fact", "accusation", "death_penalty", "imprisonment", "life_imprisonment"]


def scan_split(split):
    """One pass over a split: everything the analysis needs except the fact text itself.

    The result is cached as data/meta_<split>.parquet. `file`, `row_group` and `pos` locate
    each record's text so that later steps can read texts in random blocks."""
    cache = DATA_DIR / f"meta_{split}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    recs = []
    row_id = 0
    for fi, path in enumerate(fetch(split)):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=FIELDS).to_pydict()
            for pos, (fact, acc, death, months, life) in enumerate(zip(
                    t["fact"], t["accusation"], t["death_penalty"], t["imprisonment"],
                    t["life_imprisonment"])):
                recs.append((row_id, fi, rg, pos, fact_hash(fact), "|".join(sorted(acc)), len(acc),
                             bool(death), bool(life), float(months), raw_locality(fact),
                             max_amount(fact), max_grams(fact), bool(MITIG_RE.search(fact)),
                             bool(AGGR_RE.search(fact)), bool(RECOMMEND_RE.search(fact)),
                             bool(SENTENCE_WORDS_RE.search(fact)), len(fact)))
                row_id += 1
    meta = pd.DataFrame(recs, columns=["row_id", "file", "row_group", "pos", "h64", "charges",
                                       "n_charges", "death", "life", "months", "loc_raw", "amount",
                                       "grams", "mitig", "aggr", "recommend", "sentence_words",
                                       "n_chars"])
    meta.insert(0, "split", split)
    meta.to_parquet(cache, index=False)
    return meta



# ---------------------------------------------------------------- place-name masking
STEM_BLACKLIST = {"城关", "城区", "市区", "郊区", "新区", "高新", "开发", "经济", "工业", "中心", "人民", "市中",
                  "第一", "第二", "第三", "第四", "第五", "城中", "城东", "城西", "城南", "城北", "铁路",
                  "农垦", "矿区", "林区", "垦区", "地区", "公安", "和平", "解放", "前进", "友谊", "红旗",
                  "光明", "平安", "吉利", "复兴", "胜利", "太平", "向阳", "东方", "新华", "建设", "安全",
                  "共和", "资源", "合作", "新建", "东风", "振兴", "延长", "富民", "兴业", "温泉", "天桥",
                  "商城", "新城", "路桥", "平房", "牡丹", "七星", "九龙", "红塔", "交口", "中原", "湖滨",
                  "滨江", "马尾", "白河", "黑水", "新龙", "白沙", "东湖", "路南", "路北", "江北", "江南",
                  "河东", "河西", "山南", "城郊", "长安", "和平"}
STEM_SUFFIXES = ("特别行政区", "自治区", "自治州", "自治县", "自治旗", "新区", "地区", "省", "市", "县", "区", "州", "旗", "盟")


def build_gazetteer(raw_names):
    """Administrative units, and their stems, from the office names of training cases."""
    tokens = set()
    for name in raw_names:
        units = locality_units(name)
        for u in units or ():
            tokens.add(u)
            for suf in STEM_SUFFIXES:
                if u.endswith(suf):
                    stem = u[: -len(suf)]
                    if len(stem) >= 2 and stem not in STEM_BLACKLIST:
                        tokens.add(stem)
                    break
    return sorted(tokens)


def trie_regex(words):
    """Compile a list of literal strings into one fast regular expression via a character trie."""
    trie = {}
    for w in words:
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = True

    def to_pattern(node):
        if "" in node and len(node) == 1:
            return ""
        alts, optional = [], "" in node
        for ch in sorted(k for k in node if k):
            alts.append(re.escape(ch) + to_pattern(node[ch]))
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return "(?:" + body + ")?" if optional else body

    return to_pattern(trie)


OFFICE_RE = re.compile(r"[^\s，。、；：:,.;“”‘’（）()《》在向到对被的与和及至从将把由经于]{0,14}?(?:人民检察院|人民法院|检察院|法院|公安局|公安分局|派出所)")
_GAZ_CACHE = {}


def mask_text(text, gaz_pattern):
    """Replace office names with 某机关 and gazetteer place names with 某地."""
    rx = _GAZ_CACHE.get(gaz_pattern)
    if rx is None:
        rx = _GAZ_CACHE.setdefault(gaz_pattern, re.compile(gaz_pattern))
    text = OFFICE_RE.sub("某机关", text)
    return rx.sub("某地", text)


# ---------------------------------------------------------------- labels for figures
# English labels for the most frequent charges, so figures render without Chinese fonts.
CHARGE_EN = {
    "盗窃": "Theft", "[走私、贩卖、运输、制造]毒品": "Drug trafficking", "故意伤害": "Intentional injury",
    "抢劫": "Robbery", "诈骗": "Fraud", "受贿": "Bribe-taking", "寻衅滋事": "Picking quarrels",
    "危险驾驶": "Dangerous driving", "[组织、强迫、引诱、容留、介绍]卖淫": "Organizing prostitution",
    "[制造、贩卖、传播]淫秽物品": "Obscene materials", "容留他人吸毒": "Harbouring drug use",
    "交通肇事": "Traffic offence", "贪污": "Embezzlement (public)", "非法[持有、私藏][枪支、弹药]": "Illegal firearms",
    "故意杀人": "Intentional homicide", "开设赌场": "Running a casino", "非法持有毒品": "Drug possession",
    "职务侵占": "Embezzlement (employee)", "强奸": "Rape",
    "[伪造、变造、买卖]国家机关[公文、证件、印章]": "Forging official documents", "敲诈勒索": "Extortion",
    "[掩饰、隐瞒][犯罪所得、犯罪所得收益]": "Concealing proceeds", "信用卡诈骗": "Credit-card fraud",
    "抢夺": "Snatching", "非法占用农用地": "Occupying farmland", "赌博": "Gambling", "合同诈骗": "Contract fraud",
    "故意毁坏财物": "Property damage", "[窝藏、包庇]": "Harbouring offenders", "非法经营": "Illegal business",
    "非法吸收公众存款": "Illegal deposit-taking", "妨害公务": "Obstructing officials", "行贿": "Bribe-giving",
    "非法拘禁": "Unlawful detention", "假冒注册商标": "Trademark counterfeiting",
    "销售假冒注册商标的商品": "Selling counterfeit goods", "侵犯著作权": "Copyright infringement",
}


def charge_label(charges):
    """English label for a '|'-joined charge set; falls back to the Chinese names."""
    parts = charges.split("|") if charges else []
    return " + ".join(CHARGE_EN.get(c, c) for c in parts) if parts else "(none)"
