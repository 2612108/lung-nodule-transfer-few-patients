"""Bài 9 references: Crossref metadata by DOI -> BMEL style (ICMJE/Vancouver; >6 authors: first 6 + et al; full DOI link).
Writes refs.json (key -> formatted) and refs_cache.json."""
import json, os, time, urllib.request, re
DOIS = {
 'nlst': '10.1056/NEJMoa1102873', 'nelson': '10.1056/NEJMoa1911793', 'fleischner': '10.1148/radiol.2017161659',
 'ardila': '10.1038/s41591-019-0447-x', 'venk21': '10.1148/radiol.2021204433', 'sybil': '10.1200/JCO.22.01345',
 'willemink': '10.1148/radiol.2020192224', 'obreja': '10.1148/ryai.240636', 'tajbakhsh': '10.1109/TMI.2016.2535302',
 'shin': '10.1109/TMI.2016.2528162', 'raghu': '10.48550/arXiv.1902.07208', 'kim22': '10.1186/s12880-022-00793-7', 'kornblith': '10.1109/CVPR.2019.00277',
 'heimagenet': '10.1109/ICCV.2019.00502', 'kumar': '10.48550/arXiv.2202.10054', 'taher': '10.1016/j.media.2025.103487',
 'genesis': '10.1016/j.media.2020.101840', 'med3d': '10.48550/arXiv.1904.00625', 'fmcib': '10.1038/s42256-024-00807-9',
 'tushar': '10.48550/arXiv.2405.04605', 'veasey': '10.1109/ojemb.2025.3530841', 'chen25': '10.3390/diagnostics15121460',
 'lidc': '10.1118/1.3528204', 'luna25img': '10.5281/zenodo.14223624', 'luna25ann': '10.5281/zenodo.14673658',
 'idc': '10.1148/rg.230180', 'sybilds': '10.5281/zenodo.15643334', 'nlstseg': '10.5281/zenodo.17362624', 'lidcnlst': '10.7937/Y2DX-E334',
 'nlstds': '10.7937/TCIA.HMQ8-J677', 'dlcs': '10.1148/ryai.240248', 'dlcsds': '10.5281/zenodo.13799069',
 'he16': '10.1109/CVPR.2016.90', 'efron': '10.1201/9780429246593', 'geirhos': '10.1038/s42256-020-00257-z',
 'varo': '10.1038/s41746-022-00592-y', 'claim': '10.1148/ryai.240300', 'loshchilov': '10.48550/arXiv.1711.05101',
 'bmel_tan': '10.1007/s13534-025-00474-8', 'bmel_alter': '10.1007/s13534-023-00307-6', 'bmel_chen': '10.1007/s13534-025-00490-8', 'bmel_liu': '10.1007/s13534-024-00399-8',
 'bmel_xiao': '10.1007/s13534-024-00387-y', 'brock': '10.1056/NEJMoa1214726', 'tushar26': '10.48550/arXiv.2608.07857', 'luna25ch': '10.1148/ryai.260179', 'i3d': '10.1109/CVPR.2017.502', 'bmel_mert': '10.1007/s13534-022-00251-x', 'bmel_choi': '10.1007/s13534-024-00424-w',
}
C = json.load(open('refs_cache.json')) if os.path.exists('refs_cache.json') else {}
for k, d in DOIS.items():
    if d in C and 'error' not in C[d]: continue
    try:
        r = urllib.request.urlopen(urllib.request.Request(f'https://api.crossref.org/works/{d}', headers={'User-Agent': 'refcheck/1.0'}), timeout=30); C[d] = json.load(r)['message']
    except Exception:
        try:
            r = urllib.request.urlopen(urllib.request.Request(f'https://doi.org/{d}', headers={'Accept': 'application/vnd.citationstyles.csl+json'}), timeout=30); C[d] = json.load(r)
        except Exception as e2: C[d] = {'error': str(e2)}
    time.sleep(.3)
json.dump(C, open('refs_cache.json', 'w'))
def fmt(m, d):
    if 'error' in m: return f'UNRESOLVED {d}'
    au = m.get('author', [])
    def nm(a):
        if 'family' not in a: return a.get('name', '')
        g = ''.join(x[0] for x in re.split(r'[\s\-.]+', a.get('given', '')) if x); return f"{a['family']} {g}".strip()
    A = (', '.join(nm(a) for a in au[:6]) + ', et al' if len(au) > 6 else ', '.join(nm(a) for a in au)) if au else (m.get('publisher', '') or '')
    t = (m.get('title') or [''])[0] if isinstance(m.get('title'), list) else m.get('title', ''); t = re.sub(r'<[^>]+>', '', t).rstrip('.')
    j = (m.get('short-container-title') or m.get('container-title') or ['']); j = j[0] if isinstance(j, list) and j else (j if isinstance(j, str) else '')
    j = {'Medical Image Analysis': 'Med Image Anal', 'Radiology: Artificial Intelligence': 'Radiol Artif Intell', 'IEEE Trans. Med. Imaging': 'IEEE Trans Med Imaging', 'Medical Physics': 'Med Phys', 'RadioGraphics': 'Radiographics'}.get(j, j).replace('.', '').replace('npj', 'NPJ')
    y = (m.get('issued') or m.get('published') or {}).get('date-parts', [[None]])[0][0]
    v = m.get('volume', ''); p = m.get('page', '') or m.get('article-number', '')
    typ = m.get('type', ''); pub = m.get('publisher', '')
    if 'arXiv' in d: return f"{A}. {t}. arXiv [preprint]. {y}. https://doi.org/{d}"
    if typ == 'dataset' or 'zenodo' in d or d.startswith('10.7937'): return f"{A}. {t} [dataset]. {pub or 'Zenodo'}; {y}. https://doi.org/{d}"
    if typ in ('book', 'monograph'): return f"{A}. {t}. {pub}; {y}. https://doi.org/{d}"
    if typ == 'proceedings-article': return f"{A}. {t}. In: {(m.get('container-title') or [''])[0]}. {y}. p. {p}. https://doi.org/{d}"
    return f"{A}. {t}. {j}. {y}{(';' + v) if v else ''}{(':' + p) if p else ''}. https://doi.org/{d}"
ABBR = {'Medical Image Analysis': 'Med Image Anal', 'IEEE Transactions on Medical Imaging': 'IEEE Trans Med Imaging'}
def clean(x):
    x = re.sub(r'\s+', ' ', x)
    x = re.sub(r'(?<=[A-Za-z])\.(?= )', lambda m: m.group(0), x)
    x = re.sub(r'\b([A-Z][a-z]*)\. (?=[A-Z][a-z]*\.? )', r'\1 ', x) if False else x
    x = x.replace('?.', '?').replace('W. Wille MM', 'Wille MMW').replace('. National Lung Screening Trial (NLST)', 'National Lung Screening Trial Research Team. National Lung Screening Trial (NLST)')
    x = re.sub(r'\b([A-Z]{2,})(?= [A-Z]{1,3}[,.])', lambda m: m.group(1).capitalize(), x)
    x = x.replace('CHIKBOUNI d', 'Chikbouni D')
    for j in ('Biomed. Eng. Lett..', 'npj Digit. Med..', 'IEEE Open J. Eng. Med. Biol..', 'Radiol. Artif. Intell.', 'Radiology: Artificial Intelligence', 'Med. Phys..', 'J. Clin. Oncol..'):
        x = x.replace(j, j.replace('..', '.').replace('.', '').replace('npj', 'NPJ').replace('Radiology: Artificial Intelligence', 'Radiol Artif Intell') + '.')
    return x
R = {k: clean(fmt(C[d], d)) for k, d in DOIS.items()}
# manual overrides: published conference versions (no DOI) and volume year (review r2)
R['raghu'] = "Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: understanding transfer learning for medical imaging. In: Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019. p. 3347-57. https://doi.org/10.48550/arXiv.1902.07208"
R['kumar'] = "Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-tuning can distort pretrained features and underperform out-of-distribution. In: International Conference on Learning Representations (ICLR 2022). 2022. https://doi.org/10.48550/arXiv.2202.10054"
R['loshchilov'] = "Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR 2019). 2019. https://doi.org/10.48550/arXiv.1711.05101"
R['sybil'] = R['sybil'].replace('Tomography. JCO. ', 'Tomography. J Clin Oncol. ')
R['heimagenet'] = R['heimagenet'].replace('Dollar P', 'Dollár P')
R['bmel_mert'] = R['bmel_mert'].replace("2022;13:", "2023;13:")
R['bmel_alter'] = R['bmel_alter'].replace("2023;14:", "2024;14:")
json.dump(R, open('refs.json', 'w'), indent=1)
for k, v in R.items(): print(k, '|', v[:170])
