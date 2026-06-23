
import subprocess
import sys

PACOTES = [
    "textblob",
    "nltk",
    "spacy",
    "requests",
    "beautifulsoup4",
]

for pacote in PACOTES:
    try:
        __import__(pacote.replace("-", "_"))
    except ImportError:
        print(f"Instalando {pacote}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pacote, "-q"])

import nltk
for recurso in ["punkt", "averaged_perceptron_tagger", "wordnet",
                "stopwords", "omw-1.4", "punkt_tab",
                "averaged_perceptron_tagger_eng"]:
    try:
        nltk.data.find(f"tokenizers/{recurso}")
    except LookupError:
        nltk.download(recurso, quiet=True)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import requests
from bs4 import BeautifulSoup

from textblob import TextBlob, Word
from textblob import download_corpora

from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import ngrams, FreqDist, word_tokenize

import spacy
from collections import Counter

try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    print("Baixando modelo spaCy 'en_core_web_md'...")
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_md", "-q"])
    nlp = spacy.load("en_core_web_md")


def criar_textblob(texto: str) -> TextBlob:

    return TextBlob(texto)


def tokenizar(texto: str) -> str:

    blob = criar_textblob(texto)
    sentencas = blob.sentences
    palavras = blob.words

    linhas = [
        f"{'─'*50}",
        f"  TOKENIZAÇÃO",
        f"{'─'*50}",
        f"  Sentenças encontradas : {len(sentencas)}",
        f"  Palavras encontradas  : {len(palavras)}",
        "",
        "  ── SENTENÇAS ──",
    ]
    for i, s in enumerate(sentencas, 1):
        linhas.append(f"  [{i:02d}] {s.strip()}")

    linhas += ["", "  ── PALAVRAS ──", "  " + "  |  ".join(palavras)]
    return "\n".join(linhas)


def pos_tagging(texto: str) -> str:
    """
    Marcação de classes gramaticais (Parts-of-Speech Tagging).
    Exibe cada palavra com sua tag e descrição em português.
    """
    TAGS_PT = {
        "CC": "Conjunção coordenativa",   "CD": "Numeral cardinal",
        "DT": "Artigo/determinante",       "EX": "Existencial 'there'",
        "FW": "Palavra estrangeira",       "IN": "Preposição/conjunção",
        "JJ": "Adjetivo",                  "JJR": "Adjetivo comparativo",
        "JJS": "Adjetivo superlativo",     "LS": "Marcador de lista",
        "MD": "Modal",                     "NN": "Substantivo singular",
        "NNS": "Substantivo plural",       "NNP": "Nome próprio singular",
        "NNPS": "Nome próprio plural",     "PDT": "Pré-determinante",
        "POS": "Genitivo ('s)",            "PRP": "Pronome pessoal",
        "PRP$": "Pronome possessivo",      "RB": "Advérbio",
        "RBR": "Advérbio comparativo",     "RBS": "Advérbio superlativo",
        "RP": "Partícula",                 "SYM": "Símbolo",
        "TO": "'to'",                      "UH": "Interjeição",
        "VB": "Verbo (infinitivo)",        "VBD": "Verbo (passado)",
        "VBG": "Verbo (gerúndio)",         "VBN": "Verbo (particípio)",
        "VBP": "Verbo (presente)",         "VBZ": "Verbo (3ª pessoa)",
        "WDT": "Pronome relativo (det.)",  "WP": "Pronome relativo",
        "WP$": "Pronome relativo (poss.)", "WRB": "Advérbio relativo",
    }
    blob = criar_textblob(texto)
    linhas = [
        f"{'─'*60}",
        f"  CLASSES GRAMATICAIS (POS Tagging)",
        f"{'─'*60}",
        f"  {'PALAVRA':<20} {'TAG':<8} DESCRIÇÃO",
        f"  {'─'*58}",
    ]
    for palavra, tag in blob.tags:
        descricao = TAGS_PT.get(tag, tag)
        linhas.append(f"  {palavra:<20} {tag:<8} {descricao}")
    return "\n".join(linhas)


def extrair_noun_phrases(texto: str) -> str:
    blob = criar_textblob(texto)
    nps = list(blob.noun_phrases)
    linhas = [
        f"{'─'*50}",
        f"  SINTAGMAS NOMINAIS (Noun Phrases)",
        f"{'─'*50}",
        f"  Total encontrado: {len(nps)}",
        "",
    ]
    for i, np in enumerate(nps, 1):
        linhas.append(f"  [{i:02d}] {np}")
    if not nps:
        linhas.append("  Nenhum sintagma nominal encontrado.")
    return "\n".join(linhas)


def analisar_sentimento(texto: str) -> str:

    blob = criar_textblob(texto)
    polaridade = blob.sentiment.polarity
    subjetividade = blob.sentiment.subjectivity

    if polaridade > 0.3:
        humor = "😊  Predominantemente POSITIVO"
    elif polaridade < -0.3:
        humor = "😞  Predominantemente NEGATIVO"
    else:
        humor = "😐  NEUTRO / sem carga emocional clara"

    if subjetividade > 0.6:
        obj_label = "Altamente subjetivo (opinativo)"
    elif subjetividade < 0.3:
        obj_label = "Altamente objetivo (factual)"
    else:
        obj_label = "Moderadamente subjetivo"

    # Barra visual de polaridade
    barra_tam = 30
    pos = int((polaridade + 1) / 2 * barra_tam)
    barra = "[" + "─" * pos + "●" + "─" * (barra_tam - pos) + "]"
    escala = "  -1.0 (neg)" + " " * (barra_tam - 8) + "+1.0 (pos)"

    linhas = [
        f"{'─'*52}",
        f"  ANÁLISE DE SENTIMENTO",
        f"{'─'*52}",
        f"  Polaridade   : {polaridade:+.4f}",
        f"  Subjetividade: {subjetividade:.4f}",
        "",
        f"  {barra}",
        f"  {escala}",
        "",
        f"  Interpretação: {humor}",
        f"  Objetividade : {obj_label}",
    ]
    return "\n".join(linhas)



def pluralizar_singularizar(texto: str) -> str:

    blob = criar_textblob(texto)
    linhas = [
        f"{'─'*60}",
        f"  FLEXÃO DE NÚMERO (Plural / Singular)",
        f"{'─'*60}",
        f"  {'ORIGINAL':<20} {'PLURAL':<20} {'SINGULAR':<20}",
        f"  {'─'*58}",
    ]
    for palavra in blob.words:
        w = Word(palavra)
        try:
            plural = w.pluralize()
            singular = w.singularize()
        except Exception:
            plural = singular = "—"
        linhas.append(f"  {palavra:<20} {plural:<20} {singular:<20}")
    return "\n".join(linhas)


def corrigir_ortografia(texto: str) -> str:

    blob = criar_textblob(texto)
    corrigido = blob.correct()
    original_palavras = blob.words
    corrigido_palavras = corrigido.words

    alteracoes = [
        (o, c) for o, c in zip(original_palavras, corrigido_palavras) if o != c
    ]

    linhas = [
        f"{'─'*60}",
        f"  CORREÇÃO ORTOGRÁFICA",
        f"{'─'*60}",
        f"  Palavras alteradas: {len(alteracoes)}",
        "",
    ]

    if alteracoes:
        linhas += [f"  {'ORIGINAL':<25} → {'SUGERIDA'}", f"  {'─'*45}"]
        for orig, corr in alteracoes:
            linhas.append(f"  {orig:<25} → {corr}")
        linhas += ["", "  ── TEXTO CORRIGIDO ──", f"  {str(corrigido)}"]
    else:
        linhas.append("  Nenhum erro ortográfico detectado.")

    return "\n".join(linhas)


def stemming_lematizacao(texto: str) -> str:

    stemmer = PorterStemmer()
    lematizador = WordNetLemmatizer()
    tokens = word_tokenize(texto)

    linhas = [
        f"{'─'*65}",
        f"  STEMMING vs LEMATIZAÇÃO",
        f"{'─'*65}",
        f"  {'PALAVRA':<22} {'STEM':<22} {'LEMA':<22}",
        f"  {'─'*63}",
    ]
    for token in tokens:
        if token.isalpha():
            stem = stemmer.stem(token)
            lema = lematizador.lemmatize(token)
            linhas.append(f"  {token:<22} {stem:<22} {lema:<22}")
    return "\n".join(linhas)



def frequencia_palavras(texto: str, top_n: int = 10) -> str:

    stop = set(stopwords.words("english"))
    tokens = [t.lower() for t in word_tokenize(texto) if t.isalpha() and t.lower() not in stop]
    freq = FreqDist(tokens)
    mais_comuns = freq.most_common(top_n)

    if not mais_comuns:
        return "  Nenhuma palavra significativa encontrada."

    max_freq = mais_comuns[0][1]
    linhas = [
        f"{'─'*55}",
        f"  TOP {top_n} PALAVRAS MAIS FREQUENTES",
        f"{'─'*55}",
        f"  {'#':<4} {'PALAVRA':<20} {'FREQ':>5}  BARRA",
        f"  {'─'*53}",
    ]
    for i, (palavra, freq_val) in enumerate(mais_comuns, 1):
        barra_len = int(freq_val / max_freq * 20)
        barra = "█" * barra_len
        linhas.append(f"  {i:<4} {palavra:<20} {freq_val:>5}  {barra}")
    return "\n".join(linhas)


def definicoes_sinonimos_antonimos(palavra: str) -> str:
    """
    Busca definições, sinônimos e antônimos de uma palavra via WordNet.
    """
    synsets = wordnet.synsets(palavra)
    if not synsets:
        return f"  Nenhuma informação encontrada para '{palavra}'."

    sinonimos: set = set()
    antonimos: set = set()
    definicoes = []

    for syn in synsets:
        definicoes.append(f"  • [{syn.name()}] {syn.definition()}")
        for lemma in syn.lemmas():
            sinonimos.add(lemma.name().replace("_", " "))
            for ant in lemma.antonyms():
                antonimos.add(ant.name().replace("_", " "))

    sinonimos.discard(palavra.lower())

    linhas = [
        f"{'─'*60}",
        f"  WORDNET — '{palavra.upper()}'",
        f"{'─'*60}",
        "",
        "  ── DEFINIÇÕES ──",
    ]
    linhas += definicoes[:5]  # limita a 5 definições
    linhas += [
        "",
        "  ── SINÔNIMOS ──",
        f"  {', '.join(sorted(sinonimos)) or 'Nenhum encontrado.'}",
        "",
        "  ── ANTÔNIMOS ──",
        f"  {', '.join(sorted(antonimos)) or 'Nenhum encontrado.'}",
    ]
    return "\n".join(linhas)


def remover_stopwords(texto: str) -> str:
    stop = set(stopwords.words("english"))
    tokens = word_tokenize(texto)
    filtradas = [t for t in tokens if t.lower() not in stop]
    removidas = [t for t in tokens if t.lower() in stop and t.isalpha()]

    linhas = [
        f"{'─'*55}",
        f"  REMOÇÃO DE STOP WORDS",
        f"{'─'*55}",
        f"  Stop words removidas : {len(removidas)}",
        f"  Palavras restantes   : {len(filtradas)}",
        f"  Removidas            : {', '.join(set(removidas))}",
        "",
        "  ── TEXTO SEM STOP WORDS ──",
        f"  {' '.join(filtradas)}",
    ]
    return "\n".join(linhas)


def gerar_ngramas(texto: str, n: int = 2) -> str:
    """
    Gera e exibe os n-gramas do texto (padrão: bigramas).
    """
    tokens = word_tokenize(texto.lower())
    tokens = [t for t in tokens if t.isalpha()]
    grams = list(ngrams(tokens, n))

    nome = {1: "Unigrama", 2: "Bigrama", 3: "Trigrama"}.get(n, f"{n}-grama")
    freq = Counter(grams).most_common(15)

    linhas = [
        f"{'─'*55}",
        f"  {nome.upper()}S (n={n})",
        f"{'─'*55}",
        f"  Total gerado: {len(grams)}  |  Exibindo top {min(15, len(grams))}",
        "",
        f"  {'#':<4} {'N-GRAMA':<40} {'FREQ':>5}",
        f"  {'─'*53}",
    ]
    for i, (gram, cnt) in enumerate(freq, 1):
        linhas.append(f"  {i:<4} {' + '.join(gram):<40} {cnt:>5}")

    if not grams:
        linhas.append("  Texto curto demais para gerar n-gramas.")
    return "\n".join(linhas)


def reconhecer_entidades(texto: str) -> str:

    doc = nlp(texto)
    LABELS_PT = {
        "PERSON": "Pessoa",       "ORG": "Organização",
        "GPE": "País/Cidade",     "LOC": "Local geográfico",
        "DATE": "Data",           "TIME": "Hora",
        "MONEY": "Valor monetário","PERCENT": "Percentual",
        "PRODUCT": "Produto",     "EVENT": "Evento",
        "WORK_OF_ART": "Obra",    "LAW": "Lei/norma",
        "LANGUAGE": "Idioma",     "NORP": "Grupo/Nac.",
        "FAC": "Instalação",      "QUANTITY": "Quantidade",
        "ORDINAL": "Ordinal",     "CARDINAL": "Cardinal",
    }

    linhas = [
        f"{'─'*60}",
        f"  ENTIDADES NOMEADAS (NER) — spaCy",
        f"{'─'*60}",
        f"  Total encontrado: {len(doc.ents)}",
        "",
        f"  {'ENTIDADE':<30} {'TIPO':<12} DESCRIÇÃO",
        f"  {'─'*58}",
    ]
    if doc.ents:
        for ent in doc.ents:
            desc = LABELS_PT.get(ent.label_, ent.label_)
            linhas.append(f"  {ent.text:<30} {ent.label_:<12} {desc}")
    else:
        linhas.append("  Nenhuma entidade nomeada encontrada.")
    return "\n".join(linhas)


def similaridade_textos(texto1: str, texto2: str) -> str:
    doc1 = nlp(texto1)
    doc2 = nlp(texto2)
    sim = doc1.similarity(doc2)

    if sim > 0.85:
        interpretacao = "Textos muito similares (quase idênticos semanticamente)"
    elif sim > 0.65:
        interpretacao = "Textos moderadamente similares"
    elif sim > 0.40:
        interpretacao = "Textos com pouca similaridade"
    else:
        interpretacao = "Textos muito diferentes"

    barra_len = int(sim * 30)
    barra = "[" + "█" * barra_len + "░" * (30 - barra_len) + "]"

    linhas = [
        f"{'─'*55}",
        f"  SIMILARIDADE SEMÂNTICA — spaCy",
        f"{'─'*55}",
        f"  Texto 1 : {texto1[:50]}{'...' if len(texto1) > 50 else ''}",
        f"  Texto 2 : {texto2[:50]}{'...' if len(texto2) > 50 else ''}",
        "",
        f"  Score   : {sim:.4f}",
        f"  {barra}",
        f"   0.0 (diferente)              1.0 (idêntico)",
        "",
        f"  Interpretação: {interpretacao}",
    ]
    return "\n".join(linhas)



class AplicacaoNLP(tk.Tk):

    # ── Paleta de cores ──
    COR_FUNDO       = "#1E1E2E"
    COR_PAINEL      = "#2A2A3E"
    COR_DESTAQUE    = "#7C3AED"   # roxo
    COR_DESTAQUE2   = "#A78BFA"   # lilás
    COR_TEXTO       = "#E2E8F0"
    COR_TEXTO_DIM   = "#94A3B8"
    COR_ENTRADA     = "#16213E"
    COR_BTN_HOVER   = "#5B21B6"
    COR_SAIDA_BG    = "#0F0F1A"
    COR_SAIDA_FG    = "#A9FF96"   # verde terminal
    FONTE_MONO      = ("Consolas", 10)
    FONTE_UI        = ("Segoe UI", 10)
    FONTE_TITULO    = ("Segoe UI", 13, "bold")

    def __init__(self):
        super().__init__()
        self.title("🔬 Ferramenta de PLN — NLP Toolkit")
        self.geometry("1100x720")
        self.configure(bg=self.COR_FUNDO)
        self.resizable(True, True)
        self._construir_interface()



    def _construir_interface(self):
        self._construir_cabecalho()
        self._construir_painel_entrada()
        self._construir_painel_botoes()
        self._construir_painel_saida()
        self._construir_rodape()

    def _construir_cabecalho(self):
        cab = tk.Frame(self, bg=self.COR_DESTAQUE, pady=10)
        cab.pack(fill="x")
        tk.Label(
            cab,
            text=" Nexus 1.0",
            font=self.FONTE_TITULO,
            bg=self.COR_DESTAQUE,
            fg="white",
        ).pack()
        tk.Label(
            cab,
            text="TextBlob · NLTK · spaCy",
            font=("Segoe UI", 9),
            bg=self.COR_DESTAQUE,
            fg=self.COR_DESTAQUE2,
        ).pack()

    def _construir_painel_entrada(self):
        frame = tk.LabelFrame(
            self, text=" 📥 Entrada de Texto ",
            bg=self.COR_PAINEL, fg=self.COR_DESTAQUE2,
            font=self.FONTE_UI, bd=1, relief="groove",
        )
        frame.pack(fill="x", padx=12, pady=(10, 4))

        # ── Linha 1: botão arquivo + campo URL + botão URL ──
        linha1 = tk.Frame(frame, bg=self.COR_PAINEL)
        linha1.pack(fill="x", padx=8, pady=6)

        self._botao(linha1, "📂 Abrir Arquivo", self._abrir_arquivo).pack(side="left", padx=(0, 8))

        tk.Label(linha1, text="URL:", bg=self.COR_PAINEL,
                 fg=self.COR_TEXTO, font=self.FONTE_UI).pack(side="left")

        self.entrada_url = tk.Entry(
            linha1, bg=self.COR_ENTRADA, fg=self.COR_TEXTO,
            insertbackground=self.COR_TEXTO, relief="flat",
            font=self.FONTE_UI,
        )
        self.entrada_url.pack(side="left", fill="x", expand=True, padx=6, ipady=4)

        self._botao(linha1, "🌐 Buscar URL", self._abrir_url).pack(side="left")

        # ── Linha 2: área de texto ──
        linha2 = tk.Frame(frame, bg=self.COR_PAINEL)
        linha2.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        tk.Label(
            linha2, text="✏️  Ou digite / cole o texto abaixo:",
            bg=self.COR_PAINEL, fg=self.COR_TEXTO_DIM, font=("Segoe UI", 9),
        ).pack(anchor="w")

        scroll_e = tk.Scrollbar(linha2)
        scroll_e.pack(side="right", fill="y")

        self.txt_entrada = tk.Text(
            linha2, height=7, wrap="word",
            bg=self.COR_ENTRADA, fg=self.COR_TEXTO,
            insertbackground=self.COR_TEXTO, relief="flat",
            font=self.FONTE_MONO, yscrollcommand=scroll_e.set,
        )
        self.txt_entrada.pack(fill="both", expand=True)
        scroll_e.config(command=self.txt_entrada.yview)

    def _construir_painel_botoes(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="x", padx=12, pady=4)

        estilo = ttk.Style()
        estilo.theme_use("clam")
        estilo.configure("TNotebook",        background=self.COR_FUNDO,   borderwidth=0)
        estilo.configure("TNotebook.Tab",    background=self.COR_PAINEL,  foreground=self.COR_TEXTO_DIM,
                         padding=[10, 4],    font=("Segoe UI", 9, "bold"))
        estilo.map("TNotebook.Tab",
                   background=[("selected", self.COR_DESTAQUE)],
                   foreground=[("selected", "white")])

        abas = [
            ("A — Fundamentos",   self._aba_bloco_a),
            ("B — Sentimento",    self._aba_bloco_b),
            ("C — Palavras",      self._aba_bloco_c),
            ("D — Estatística",   self._aba_bloco_d),
            ("E — spaCy",         self._aba_bloco_e),
        ]
        for titulo, construtor in abas:
            frame = tk.Frame(nb, bg=self.COR_PAINEL, pady=6, padx=8)
            nb.add(frame, text=titulo)
            construtor(frame)

    def _aba_bloco_a(self, frame):
        bts = [
            ("🔤 Tokenizar",           lambda: self._executar(tokenizar)),
            ("🏷️  POS Tagging",         lambda: self._executar(pos_tagging)),
            ("📌 Noun Phrases",         lambda: self._executar(extrair_noun_phrases)),
        ]
        self._linha_botoes(frame, bts)

    def _aba_bloco_b(self, frame):
        bts = [("💬 Analisar Sentimento", lambda: self._executar(analisar_sentimento))]
        self._linha_botoes(frame, bts)

    def _aba_bloco_c(self, frame):
        bts = [
            ("🔢 Plural / Singular",    lambda: self._executar(pluralizar_singularizar)),
            ("✅ Corrigir Ortografia",   lambda: self._executar(corrigir_ortografia)),
            ("🌱 Stem / Lema",           lambda: self._executar(stemming_lematizacao)),
        ]
        self._linha_botoes(frame, bts)

    def _aba_bloco_d(self, frame):
        bts = [
            ("📊 Freq. Palavras",        lambda: self._executar(frequencia_palavras)),
            ("📖 WordNet",               self._acionar_wordnet),
            ("🚫 Rem. Stop Words",       lambda: self._executar(remover_stopwords)),
            ("🔗 N-gramas",              self._acionar_ngramas),
        ]
        self._linha_botoes(frame, bts)

    def _aba_bloco_e(self, frame):
        bts = [
            ("🏷️  Entidades (NER)",      lambda: self._executar(reconhecer_entidades)),
            ("🔁 Similaridade",          self._acionar_similaridade),
        ]
        self._linha_botoes(frame, bts)

    def _construir_painel_saida(self):
        frame = tk.LabelFrame(
            self, text=" 📤 Resultado ",
            bg=self.COR_SAIDA_BG, fg=self.COR_DESTAQUE2,
            font=self.FONTE_UI, bd=1, relief="groove",
        )
        frame.pack(fill="both", expand=True, padx=12, pady=(4, 4))

        scroll_s = tk.Scrollbar(frame)
        scroll_s.pack(side="right", fill="y")

        self.txt_saida = tk.Text(
            frame, wrap="word", state="disabled",
            bg=self.COR_SAIDA_BG, fg=self.COR_SAIDA_FG,
            insertbackground=self.COR_SAIDA_FG, relief="flat",
            font=self.FONTE_MONO, yscrollcommand=scroll_s.set,
        )
        self.txt_saida.pack(fill="both", expand=True, padx=4, pady=4)
        scroll_s.config(command=self.txt_saida.yview)

    def _construir_rodape(self):
        rod = tk.Frame(self, bg=self.COR_FUNDO)
        rod.pack(fill="x", pady=(0, 6))
        self._botao(rod, "🗑️  Limpar Tudo", self._limpar, cor_bg="#374151").pack(side="right", padx=12)
        self.label_status = tk.Label(
            rod, text="Pronto.", bg=self.COR_FUNDO,
            fg=self.COR_TEXTO_DIM, font=("Segoe UI", 9),
        )
        self.label_status.pack(side="left", padx=12)


    def _botao(self, pai, texto, comando, cor_bg=None):
        cor = cor_bg or self.COR_DESTAQUE
        btn = tk.Button(
            pai, text=texto, command=comando,
            bg=cor, fg="white", relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10, pady=5, cursor="hand2",
            activebackground=self.COR_BTN_HOVER, activeforeground="white",
        )
        return btn

    def _linha_botoes(self, frame, lista):
        for texto, cmd in lista:
            self._botao(frame, texto, cmd).pack(side="left", padx=4)

    def _obter_texto(self) -> str | None:
        texto = self.txt_entrada.get("1.0", tk.END).strip()
        if not texto:
            messagebox.showwarning("Aviso", "Nenhum texto na área de entrada.\n"
                                            "Digite, cole, abra um arquivo ou busque uma URL.")
            return None
        return texto

    def _exibir(self, resultado: str):
        self.txt_saida.config(state="normal")
        self.txt_saida.delete("1.0", tk.END)
        self.txt_saida.insert(tk.END, resultado)
        self.txt_saida.config(state="disabled")

    def _status(self, msg: str):
        self.label_status.config(text=msg)
        self.update_idletasks()


    def _abrir_arquivo(self):
        caminho = filedialog.askopenfilename(
            filetypes=[("Arquivos de texto", "*.txt"), ("Todos", "*.*")]
        )
        if not caminho:
            return
        try:
            with open(caminho, encoding="utf-8") as f:
                conteudo = f.read()
            self.txt_entrada.delete("1.0", tk.END)
            self.txt_entrada.insert(tk.END, conteudo)
            self._status(f"Arquivo carregado: {caminho}")
        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível abrir o arquivo.\n{e}")

    def _abrir_url(self):
        url = self.entrada_url.get().strip()
        if not url:
            messagebox.showwarning("Aviso", "Digite uma URL.")
            return
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        try:
            self._status("Buscando URL...")
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            titulo = soup.title.string if soup.title else "Sem título"
            paragrafos = soup.select("p")
            texto = "\n\n".join(
                p.get_text(strip=True) for p in paragrafos if p.get_text(strip=True)
            )[:3000]
            self.txt_entrada.delete("1.0", tk.END)
            self.txt_entrada.insert(tk.END, f"TÍTULO: {titulo}\n\n{texto}")
            self._status(f"URL carregada: {titulo}")
        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível acessar a URL.\n{e}")

    def _executar(self, funcao):
        texto = self._obter_texto()
        if texto is None:
            return
        try:
            self._status(f"Executando {funcao.__name__}...")
            resultado = funcao(texto)
            self._exibir(resultado)
            self._status("Concluído.")
        except Exception as e:
            messagebox.showerror("Erro na análise", str(e))
            self._status("Erro.")

    def _acionar_wordnet(self):
        palavra = simpledialog.askstring(
            "WordNet", "Digite a palavra para buscar definições, sinônimos e antônimos:"
        )
        if not palavra:
            return
        try:
            self._status("Consultando WordNet...")
            resultado = definicoes_sinonimos_antonimos(palavra.strip())
            self._exibir(resultado)
            self._status("Concluído.")
        except Exception as e:
            messagebox.showerror("Erro", str(e))

    def _acionar_ngramas(self):
        texto = self._obter_texto()
        if texto is None:
            return
        n = simpledialog.askinteger(
            "N-gramas", "Informe o valor de N (ex: 2 para bigramas, 3 para trigramas):",
            minvalue=1, maxvalue=6,
        )
        if n is None:
            return
        try:
            self._status(f"Gerando {n}-gramas...")
            resultado = gerar_ngramas(texto, n)
            self._exibir(resultado)
            self._status("Concluído.")
        except Exception as e:
            messagebox.showerror("Erro", str(e))

    def _acionar_similaridade(self):
        texto1 = self._obter_texto()
        if texto1 is None:
            return
        texto2 = simpledialog.askstring(
            "Similaridade", "Digite o segundo texto para comparar:"
        )
        if not texto2:
            return
        try:
            self._status("Calculando similaridade...")
            resultado = similaridade_textos(texto1, texto2.strip())
            self._exibir(resultado)
            self._status("Concluído.")
        except Exception as e:
            messagebox.showerror("Erro", str(e))

    def _limpar(self):
        self.txt_entrada.delete("1.0", tk.END)
        self.txt_saida.config(state="normal")
        self.txt_saida.delete("1.0", tk.END)
        self.txt_saida.config(state="disabled")
        self.entrada_url.delete(0, tk.END)
        self._status("Limpo.")



if __name__ == "__main__":
    app = AplicacaoNLP()
    app.mainloop()