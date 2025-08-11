// tokenizer.js
// توكنيزر بسيط وعملي للعمل في المتصفح (char-level & word-level)
// يدعم: بناء قاموس من نصوص، encode, decode، حفظ/تحميل القاموس.
// Author: مساعد يونس (نسخة أولية، قابلة للتطوير)

// Usage example:
// const tk = new SimpleTokenizer();
// await tk.buildFromText(["هذا نص عربي.", "Another english sentence."], {method:'char', minFreq:1, maxVocab:5000});
// const ids = tk.encode("مرحبا");
// const s = tk.decode(ids);
// tk.saveToLocalStorage('my-tk-1'); // أو tk.downloadJSON('my-tk-1');

(function(global){
  class SimpleTokenizer {
    constructor(opts = {}) {
      // خيارات افتراضية
      this.method = opts.method || 'char'; // 'char' أو 'word'
      this.minFreq = opts.minFreq || 1;
      this.maxVocab = opts.maxVocab || 50000; // حد أقصى للقاموس (بدون احتساب التوكنات الخاصة)
      this.specialTokens = {
        pad: opts.padToken || '<pad>',
        unk: opts.unkToken || '<unk>',
        bos: opts.bosToken || '<bos>',
        eos: opts.eosToken || '<eos>'
      };

      // البيانات الأساسية
      this.tokenToId = {};   // map token -> id (عدد صحيح)
      this.idToToken = [];   // index -> token
      this.vocabBuilt = false;

      // إعداد مبدئي: اضف التوكنات الخاصة أولاً
      this._resetVocab();
    }

    _resetVocab(){
      this.tokenToId = {};
      this.idToToken = [];

      // Reserve 0.. for special tokens in fixed order
      this._addToken(this.specialTokens.pad); // id 0
      this._addToken(this.specialTokens.unk); // id 1
      this._addToken(this.specialTokens.bos); // id 2
      this._addToken(this.specialTokens.eos); // id 3

      this.vocabBuilt = false;
    }

    _addToken(tok){
      if(!(tok in this.tokenToId)){
        const id = this.idToToken.length;
        this.idToToken.push(tok);
        this.tokenToId[tok] = id;
        return id;
      }
      return this.tokenToId[tok];
    }

    // Normalize text: NFC, trim, collapse spaces, lowercase for latin
    normalize(text){
      if(typeof text !== 'string') return '';
      // Unicode normalize
      let s = text.normalize('NFC');
      // Replace multiple whitespace with single space
      s = s.replace(/\s+/g, ' ');
      // Trim
      s = s.trim();
      // Lowercase only basic latin letters
      s = s.replace(/[A-Za-z]/g, c => c.toLowerCase());
      return s;
    }

    // Build vocab from a string or array of strings
    // options: {method:'char'|'word', minFreq:1, maxVocab:50000}
    async buildFromText(corpus, options = {}){
      this.method = options.method || this.method;
      this.minFreq = options.minFreq || this.minFreq;
      this.maxVocab = options.maxVocab || this.maxVocab;

      // Accept string or array
      let texts = [];
      if(!corpus) texts = [];
      else if(typeof corpus === 'string') texts = [corpus];
      else if(Array.isArray(corpus)) texts = corpus;
      else throw new Error('corpus must be string or array of strings');

      // Frequency map
      const freq = new Map();

      for(let raw of texts){
        if(!raw) continue;
        const s = this.normalize(raw);
        if(this.method === 'char'){
          for(let ch of s){
            // keep the char as token (including spaces)
            const t = ch;
            freq.set(t, (freq.get(t) || 0) + 1);
          }
        } else if(this.method === 'word'){
          // split by spaces (simple)
          const words = s.split(' ');
          for(let w of words){
            if(w.length === 0) continue;
            freq.set(w, (freq.get(w) || 0) + 1);
          }
        } else {
          throw new Error('Unknown tokenization method: ' + this.method);
        }
        // Yield to event loop for large corpora (avoid blocking UI)
        await new Promise(resolve => setTimeout(resolve, 0));
      }

      // Filter by minFreq and sort by frequency desc
      const items = Array.from(freq.entries())
        .filter(([tok, c]) => c >= this.minFreq)
        .sort((a,b) => b[1] - a[1]);

      // Limit to maxVocab
      const limited = items.slice(0, this.maxVocab);

      // Rebuild vocab from scratch (keeping special tokens at front)
      this._resetVocab();
      for(const [tok, c] of limited){
        this._addToken(tok);
      }

      this.vocabBuilt = true;
      return {
        size: this.idToToken.length,
        tokensAdded: limited.length
      };
    }

    // Encode string -> Uint32Array (sequence of ids)
    // Options: {addBos: false, addEos: false, maxLen: null, padTo: null}
    encode(text, options = {}){
      if(!this.vocabBuilt){
        throw new Error('Vocabulary not built. Call buildFromText() first.');
      }
      const norm = this.normalize(text);
      let toks = [];
      if(this.method === 'char'){
        for(let ch of norm) toks.push(ch);
      } else {
        toks = norm.length ? norm.split(' ') : [];
      }

      const ids = [];
      if(options.addBos) ids.push(this.tokenToId[this.specialTokens.bos]);
      for(const t of toks){
        if(t in this.tokenToId){
          ids.push(this.tokenToId[t]);
        } else {
          ids.push(this.tokenToId[this.specialTokens.unk]);
        }
      }
      if(options.addEos) ids.push(this.tokenToId[this.specialTokens.eos]);

      // handle maxLen / padding
      if(options.maxLen && ids.length > options.maxLen){
        // truncate (keep front)
        return Uint32Array.from(ids.slice(0, options.maxLen));
      }
      if(options.padTo && ids.length < options.padTo){
        const padId = this.tokenToId[this.specialTokens.pad];
        const out = new Uint32Array(options.padTo);
        out.fill(padId);
        out.set(ids, 0);
        return out;
      }
      return Uint32Array.from(ids);
    }

    // Decode Uint32Array or array of ids -> string
    // Options: {skipSpecial: true}
    decode(ids, options = {}){
      if(!this.vocabBuilt){
        throw new Error('Vocabulary not built. Call buildFromText() first.');
      }
      if(!ids) return '';
      const arr = (ids instanceof Uint32Array) ? Array.from(ids) : ids.slice ? ids.slice() : Array.from(ids);
      const skipSpecial = options.skipSpecial !== undefined ? options.skipSpecial : true;

      const parts = [];
      for(const id of arr){
        const tok = (id >=0 && id < this.idToToken.length) ? this.idToToken[id] : this.specialTokens.unk;
        if(skipSpecial && Object.values(this.specialTokens).includes(tok)) continue;
        parts.push(tok);
      }
      if(this.method === 'char'){
        return parts.join('');
      } else {
        return parts.join(' ').replace(/\s+/g,' ').trim();
      }
    }

    // quick helpers
    tokenToIndex(token){
      return this.tokenToId[token] !== undefined ? this.tokenToId[token] : this.tokenToId[this.specialTokens.unk];
    }
    indexToToken(idx){
      return (idx >=0 && idx < this.idToToken.length) ? this.idToToken[idx] : this.specialTokens.unk;
    }

    // Save / load vocab as JSON string
    // getJSON() -> JSON string
    getJSON(){
      const payload = {
        method: this.method,
        minFreq: this.minFreq,
        maxVocab: this.maxVocab,
        specialTokens: this.specialTokens,
        idToToken: this.idToToken
      };
      return JSON.stringify(payload);
    }

    // load from JSON string/object
    loadJSON(json){
      const obj = (typeof json === 'string') ? JSON.parse(json) : json;
      this.method = obj.method || this.method;
      this.minFreq = obj.minFreq || this.minFreq;
      this.maxVocab = obj.maxVocab || this.maxVocab;
      this.specialTokens = obj.specialTokens || this.specialTokens;
      this.idToToken = obj.idToToken || [];
      // rebuild tokenToId
      this.tokenToId = {};
      for(let i=0;i<this.idToToken.length;i++){
        this.tokenToId[this.idToToken[i]] = i;
      }
      // ensure special tokens exist
      for(const k of Object.values(this.specialTokens)){
        if(!(k in this.tokenToId)){
          this._addToken(k);
        }
      }
      this.vocabBuilt = true;
    }

    // Save to localStorage (key) — convenient for browser testing
    saveToLocalStorage(key = 'simple-tokenizer'){
      try{
        const j = this.getJSON();
        localStorage.setItem(key, j);
        return true;
      }catch(e){
        console.warn('saveToLocalStorage failed', e);
        return false;
      }
    }

    // Load from localStorage key
    loadFromLocalStorage(key = 'simple-tokenizer'){
      try{
        const j = localStorage.getItem(key);
        if(!j) return false;
        this.loadJSON(j);
        return true;
      }catch(e){
        console.warn('loadFromLocalStorage failed', e);
        return false;
      }
    }

    // Trigger a download of the tokenizer JSON (for backup)
    downloadJSON(filename = 'tokenizer.json'){
      const j = this.getJSON();
      const blob = new Blob([j], {type:'application/json'});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }

    // Utility: load from a local file input (File object)
    async loadFromFile(file){
      if(!(file instanceof File)) throw new Error('Expected File');
      const text = await file.text();
      this.loadJSON(text);
      return true;
    }
  }

  // export to global
  if(typeof module !== 'undefined' && typeof module.exports !== 'undefined'){
    module.exports = SimpleTokenizer;
  } else {
    global.SimpleTokenizer = SimpleTokenizer;
  }
})(this);