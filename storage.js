// storage.js
// حفظ/تحميل النموذج (IndexedDB) + حفظ/تحميل Tokenizer (localStorage)
// يعتمد على AIModel.getModel() و global.tk (SimpleTokenizer)

(function(global){
  const MODEL_KEY = 'ai-chat-model-v1';
  const TOKENIZER_KEY = 'ai-chat-tokenizer-v1';

  async function saveModelAndTokenizer(){
    const model = global.AIModel && global.AIModel.getModel();
    if(!model){
      throw new Error('لا يوجد نموذج لحفظه.');
    }
    // save model to IndexedDB
    await model.save(`indexeddb://${MODEL_KEY}`);
    // save tokenizer JSON to localStorage
    try{
      if(global.tk && typeof global.tk.getJSON === 'function'){
        localStorage.setItem(TOKENIZER_KEY, global.tk.getJSON());
      }
    }catch(e){
      console.warn('فشل حفظ tokenizer:', e);
    }
    return true;
  }

  async function loadModelAndTokenizer(){
    // try load tokenizer first
    try{
      const tkJson = localStorage.getItem(TOKENIZER_KEY);
      if(tkJson && global.tk && typeof global.tk.loadJSON === 'function'){
        global.tk.loadJSON(tkJson);
      }
    }catch(e){
      console.warn('فشل تحميل tokenizer من localStorage:', e);
    }

    // try load model
    try{
      const loaded = await tf.loadLayersModel(`indexeddb://${MODEL_KEY}`);
      if(global.AIModel && typeof global.AIModel.setModel === 'function'){
        global.AIModel.setModel(loaded);
      }
      return loaded;
    }catch(e){
      console.warn('لم يتم العثور على نموذج محفوظ في IndexedDB أو حدث خطأ:', e);
      return null;
    }
  }

  async function clearSaved(){
    try{
      await tf.io.removeModel(`indexeddb://${MODEL_KEY}`);
    }catch(e){
      console.warn('clearSaved model error', e);
    }
    try{
      localStorage.removeItem(TOKENIZER_KEY);
    }catch(e){}
    return true;
  }

  global.AIStorage = {
    saveModelAndTokenizer,
    loadModelAndTokenizer,
    clearSaved,
    keys: {
      MODEL_KEY,
      TOKENIZER_KEY
    }
  };
})(window);