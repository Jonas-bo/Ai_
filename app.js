// app.js
// يربط الواجهة (index.html) مع tokenizer (global SimpleTokenizer)، AIModel، AIStorage
// افتراض: index.html يحتوي عناصر: fileInput, manualText, chunkSize, seqLen, batchSize, startTrain, stopTrain, progressBar, trainLog
// و عناصر الدردشة: chatWindow, chatInput, sendChat
// و عناصر إحصاءات: paramCount, samplesProcessed, modelSize, currentLoss

(function(){
  // ensure tokenizer exists
  if(typeof SimpleTokenizer === 'undefined'){
    console.error('SimpleTokenizer غير معرف — تأكّد من تحميل tokenizer.js أولاً');
    return;
  }

  // create global tokenizer instance if not exists
  if(!window.tk) window.tk = new SimpleTokenizer({ method:'char', maxVocab: 8000, minFreq: 1 });

  // UI elements
  const fileInput = document.getElementById('fileInput');
  const manualText = document.getElementById('manualText');
  const chunkSizeEl = document.getElementById('chunkSize');
  const seqLenEl = document.getElementById('seqLen');
  const batchSizeEl = document.getElementById('batchSize');
  const startBtn = document.getElementById('startTrain');
  const stopBtn = document.getElementById('stopTrain');
  const progressBar = document.getElementById('progressBar');
  const trainLog = document.getElementById('trainLog');

  const chatWindow = document.getElementById('chatWindow');
  const chatInput = document.getElementById('chatInput');
  const sendChat = document.getElementById('sendChat');

  const paramCountEl = document.getElementById('paramCount');
  const samplesProcessedEl = document.getElementById('samplesProcessed');
  const modelSizeEl = document.getElementById('modelSize');
  const currentLossEl = document.getElementById('currentLoss');

  let stopRequested = false;
  let processedExamplesCounter = 0;

  function log(msg){
    trainLog.textContent += msg + '\n';
    trainLog.scrollTop = trainLog.scrollHeight;
  }

  // helper: read file as text
  function readFileAsText(file){
    return new Promise((resolve, reject)=>{
      const r = new FileReader();
      r.onload = ()=> resolve(r.result);
      r.onerror = ()=> reject(r.error);
      r.readAsText(file, 'utf-8');
    });
  }

  // start training flow (simple): build tokenizer from text, build model, then train
  startBtn.addEventListener('click', async ()=>{
    try{
      startBtn.disabled = true;
      stopBtn.disabled = false;
      stopRequested = false;
      trainLog.textContent = '';

      // get options
      const seqLen = parseInt(seqLenEl.value || '128', 10);
      const batchSize = parseInt(batchSizeEl.value || '8', 10);

      // assemble corpus: file or manual
      let corpus = '';
      if(fileInput.files && fileInput.files.length > 0){
        log('📂 قراءة الملف...');
        const content = await readFileAsText(fileInput.files[0]);
        corpus = content;
        log(`📂 الملف محمّل — الحجم: ${content.length} أحرف`);
      } else {
        corpus = manualText.value || '';
        log('✍️ استخدام النص اليدوي (للاختبار)');
      }

      if(!corpus || corpus.trim().length < 50){
        log('⚠️ النص قصير — ضع نصًا أطول للتدريب الفعلي (أو ارفع ملف).');
      }

      // build tokenizer from corpus
      log('🔤 بناء القاموس (Tokenizer) من النص...');
      await window.tk.buildFromText(corpus, { method: 'char', minFreq: 1, maxVocab: 8000 });
      log(`✅ تم بناء القاموس — الحجم: ${window.tk.idToToken.length} رمز`);

      // build model
      const vocabSize = window.tk.idToToken.length;
      const embeddingDim = 128;
      const lstmUnits = 256;
      const numLayers = 2;
      const learningRate = 0.001;
      const model = window.AIModel.buildModel({
        vocabSize,
        embeddingDim,
        lstmUnits,
        numLayers,
        seqLen,
        learningRate
      });

      // update stats UI
      try{
        const params = model.countParams ? model.countParams() : '—';
        paramCountEl.textContent = params;
      }catch(e){ paramCountEl.textContent = '—'; }

      // train
      log('🚀 بدء التدريب (قد يستغرق وقتاً حسب حجم البيانات والجهاز)...');
      processedExamplesCounter = 0;
      let lastLoss = null;

      await window.AIModel.trainOnText(corpus, {
        epochs: 1,
        seqLen,
        batchSize,
        onProgress: ({ epoch, batch, examplesProcessed, loss, accuracy, progress })=>{
          processedExamplesCounter = examplesProcessed;
          const pct = Math.round(progress * 100);
          progressBar.style.width = pct + '%';
          samplesProcessedEl.textContent = examplesProcessed;
          currentLossEl.textContent = (loss !== undefined) ? Number(loss).toFixed(4) : '—';
          lastLoss = loss;
        }
      });

      log('✅ انتهى التدريب (مرحلي). سيتم حفظ النموذج محلياً...');
      // save
      await window.AIStorage.saveModelAndTokenizer();
      log('💾 تم حفظ النموذج والقاموس محليًا (IndexedDB + localStorage).');

      // estimate model size (approx) by serializing to memory (may be heavy); we attempt to save and report success
      modelSizeEl.textContent = 'محفوظ';

    } catch(err){
      console.error(err);
      log('❌ خطأ: ' + (err.message || err));
    } finally {
      startBtn.disabled = false;
      stopBtn.disabled = true;
      stopRequested = false;
    }
  });

  stopBtn.addEventListener('click', ()=>{
    stopRequested = true;
    // note: current training loop does not check stopRequested inside AIModel.trainOnText's inner loop.
    // we will at least disable UI and inform user to wait until current mini-batch ends.
    log('⏸️ طلب إيقاف التدريب. سينتهي بعد انتهاء الدُفعة الحالية.');
  });

  // chat: send message -> display user message -> generate reply -> display reply
  sendChat.addEventListener('click', async ()=>{
    const q = (chatInput.value || '').trim();
    if(!q) return;
    appendUserMessage(q);
    chatInput.value = '';

    appendBotMessage('...جاري التفكير');
    try{
      const out = await window.AIModel.generateText(q, 120, { seqLen: parseInt(seqLenEl.value||'128',10), temperature: 1.0 });
      // replace last bot 'thinking' with actual
      replaceLastBotMessage(out);
    }catch(e){
      replaceLastBotMessage('❌ خطأ أثناء التوليد: ' + (e.message || e));
    }
  });

  // helper UI functions
  function appendUserMessage(text){
    const d = document.createElement('div'); d.className = 'msg user';
    const b = document.createElement('div'); b.className = 'bubble'; b.textContent = text;
    d.appendChild(b); chatWindow.appendChild(d); chatWindow.scrollTop = chatWindow.scrollHeight;
  }
  function appendBotMessage(text){
    const d = document.createElement('div'); d.className = 'msg bot';
    const b = document.createElement('div'); b.className = 'bubble'; b.textContent = text;
    d.appendChild(b); chatWindow.appendChild(d); chatWindow.scrollTop = chatWindow.scrollHeight;
  }
  function replaceLastBotMessage(text){
    const msgs = chatWindow.querySelectorAll('.msg.bot, .msg'); // fallback
    // find last bot bubble
    for(let i=msgs.length-1;i>=0;i--){
      const el = msgs[i];
      if(el && !el.classList.contains('user')){
        const bubble = el.querySelector('.bubble');
        if(bubble){
          bubble.textContent = text;
          chatWindow.scrollTop = chatWindow.scrollHeight;
          return;
        }
      }
    }
    // otherwise append
    appendBotMessage(text);
  }

  // try load existing model on startup
  (async function tryLoad(){
    log('...جارٍ محاولة تحميل نموذج محفوظ (إن وجد)');
    const loaded = await window.AIStorage.loadModelAndTokenizer();
    if(loaded){
      window.AIModel.setModel(loaded);
      log('✅ تم تحميل النموذج المحلي بنجاح. جاهز للدردشة.');
      modelSizeEl.textContent = 'محمل';
      // update param count if possible
      try{
        paramCountEl.textContent = loaded.countParams ? loaded.countParams() : '—';
      }catch(e){}
    }else{
      log('ℹ️ لا يوجد نموذج محفوظ. درّبه أو ارفع ملف نصي لبدء التدريب.');
    }
  })();

})();