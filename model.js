// model.js
// يعطيك: createModel, trainOnText, generateText, getModel, setModel
// يعمل مع TensorFlow.js المدرج في index.html (global `tf`) ومع SimpleTokenizer (global `SimpleTokenizer`).

(function(global){
  let model = null;
  let config = {
    vocabSize: 1000,
    embeddingDim: 128,
    lstmUnits: 256,
    numLayers: 2,
    seqLen: 128,
    learningRate: 0.001
  };

  function getModel(){
    return model;
  }
  function setModel(m){
    if(model){ try{ model.dispose(); }catch(e){} }
    model = m;
  }

  function buildModel(userConfig = {}){
    // merge config
    config = Object.assign({}, config, userConfig);
    const {vocabSize, embeddingDim, lstmUnits, numLayers, seqLen, learningRate} = config;

    if(model){
      try{ model.dispose(); } catch(e){}
      model = null;
    }

    const inp = tf.input({shape: [seqLen], dtype: 'int32'});
    // Embedding: use tf.layers.embedding (returns float32)
    const emb = tf.layers.embedding({
      inputDim: vocabSize,
      outputDim: embeddingDim,
      inputLength: seqLen
    }).apply(inp);

    // stack LSTM layers
    let last = emb;
    for(let i=0;i<numLayers;i++){
      const returnSeq = (i < numLayers - 1); // return sequences except last
      last = tf.layers.lstm({
        units: lstmUnits,
        returnSequences: returnSeq,
        recurrentActivation: 'sigmoid',
        activation: 'tanh'
      }).apply(last);
    }

    const out = tf.layers.dense({units: vocabSize, activation: 'softmax'}).apply(last);

    model = tf.model({inputs: inp, outputs: out});
    const optimizer = tf.train.adam(learningRate);
    model.compile({
      optimizer,
      loss: 'sparseCategoricalCrossentropy',
      metrics: ['sparseCategoricalAccuracy']
    });

    console.log('✅ تم إنشاء النموذج (LSTM) مع الإعدادات:', config);
    return model;
  }

  // generate batch generator from tokenIds (Uint32Array or Array)
  function* batchGenerator(tokenIds, seqLen, batchSize){
    // sliding window: example i -> input tokenIds[i..i+seqLen-1], label tokenIds[i+seqLen]
    const N = tokenIds.length;
    const maxStart = N - seqLen - 1;
    let i = 0;
    while(i <= maxStart){
      const currentBatchSize = Math.min(batchSize, maxStart - i + 1);
      // allocate typed arrays
      const xs = new Int32Array(currentBatchSize * seqLen);
      const ys = new Int32Array(currentBatchSize);
      let b = 0;
      while(b < currentBatchSize && i <= maxStart){
        for(let t=0;t<seqLen;t++){
          xs[b*seqLen + t] = tokenIds[i + t];
        }
        ys[b] = tokenIds[i + seqLen];
        i++;
        b++;
      }
      yield { xs, ys, examples: currentBatchSize };
    }
  }

  // Train on one big text (注意: for very large text you should stream chunks)
  async function trainOnText(text, options = {}){
    if(!model){
      // try to build model from tokenizer if available
      if(global.tk && global.tk.vocabBuilt){
        buildModel({
          vocabSize: global.tk.idToToken.length,
          seqLen: options.seqLen || config.seqLen,
          embeddingDim: options.embeddingDim || config.embeddingDim,
          lstmUnits: options.lstmUnits || config.lstmUnits,
          numLayers: options.numLayers || config.numLayers,
          learningRate: options.learningRate || config.learningRate
        });
      } else {
        throw new Error('لا يوجد نموذج ولا tokenizer جاهز. شغّل tokenizer أو أنشئ نموذجاً يدوياً.');
      }
    }

    const seqLen = options.seqLen || config.seqLen;
    const batchSize = options.batchSize || 8;
    const epochs = options.epochs || 1;
    const onProgress = typeof options.onProgress === 'function' ? options.onProgress : ()=>{};

    // tokenize text into ids (no BOS/EOS)
    const idsUint = global.tk.encode(text, { addBos:false, addEos:false });
    const tokenIds = Array.from(idsUint); // use normal array for indexing

    if(tokenIds.length < seqLen + 1){
      throw new Error('البيانات قصيرة جدًا بالنسبة لطول التسلسل seqLen. استخدم نصًا أطول أو قلل seqLen.');
    }

    // training loop
    let totalExamples = 0;
    // count total possible examples for progress calculation
    const totalPossible = tokenIds.length - seqLen;

    for(let ep=0; ep<epochs; ep++){
      // reset generator
      const gen = batchGenerator(tokenIds, seqLen, batchSize);
      let batchIndex = 0;
      for(const batch of gen){
        // prepare tensors
        const { xs, ys, examples } = batch;
        // xs is Int32Array flat shape [examples*seqLen]
        const xsTensor = tf.tensor2d(xs, [examples, seqLen], 'int32');
        const ysTensor = tf.tensor1d(ys, 'int32');

        // fit for one epoch on this small dataset (epochs:1, batchSize:examples)
        // we set shuffle=false because sliding windows are already sequential
        const history = await model.fit(xsTensor, ysTensor, {
          epochs: 1,
          batchSize: examples,
          shuffle: false,
          verbose: 0,
          callbacks: {
            onEpochEnd: async (epoch, logs) => {
              // report progress
              totalExamples += examples;
              const progress = Math.min(1, totalExamples / (totalPossible * epochs));
              onProgress({
                epoch: ep+1,
                batch: batchIndex,
                examplesProcessed: totalExamples,
                loss: logs.loss,
                accuracy: logs.sparseCategoricalAccuracy || (logs.sparse_categorical_accuracy || 0),
                progress
              });
              // give UI a chance to update
              await tf.nextFrame();
            }
          }
        });

        // cleanup
        xsTensor.dispose();
        ysTensor.dispose();
        batchIndex++;
      }
    }

    return true;
  }

  // sampling helper
  function sampleFromLogits(logitsArray, temperature=1.0){
    // logitsArray: Float32Array
    if(temperature <= 0){
      // greedy
      let maxI = 0;
      for(let i=1;i<logitsArray.length;i++) if(logitsArray[i] > logitsArray[maxI]) maxI = i;
      return maxI;
    }
    // apply temperature and softmax
    const scaled = new Float32Array(logitsArray.length);
    let max = -Infinity;
    for(let i=0;i<logitsArray.length;i++){
      const v = logitsArray[i] / temperature;
      scaled[i] = Math.exp(v);
      if(scaled[i] > max) max = scaled[i];
    }
    // sum
    let sum = 0;
    for(let i=0;i<scaled.length;i++) sum += scaled[i];
    // sample
    let r = Math.random() * sum;
    for(let i=0;i<scaled.length;i++){
      r -= scaled[i];
      if(r <= 0) return i;
    }
    return scaled.length - 1;
  }

  // generate text given seed (string)
  async function generateText(seed, length = 60, options = {}){
    if(!model) throw new Error('النموذج غير جاهز. درّبه أو حمّله أولاً.');

    const seqLen = options.seqLen || config.seqLen;
    const temperature = options.temperature !== undefined ? options.temperature : 1.0;
    // encode seed
    let seedIds = Array.from(global.tk.encode(seed || '', { addBos:false, addEos:false }));
    // ensure at least seqLen by padding with pad token id (0)
    const padId = global.tk.tokenToIndex(global.tk.specialTokens.pad);

    // maintain generated ids array (start from seed)
    let generated = seedIds.slice();

    for(let step = 0; step < length; step++){
      // take last seqLen tokens, pad left with padId if needed
      const inputSeq = new Int32Array(seqLen);
      const start = Math.max(0, generated.length - seqLen);
      let j = 0;
      // fill with pad on left
      for(; j < seqLen - (generated.length - start); j++){
        inputSeq[j] = padId;
      }
      // copy tail
      for(let k = start; k < generated.length; k++, j++){
        inputSeq[j] = generated[k];
      }

      const inputTensor = tf.tensor2d(inputSeq, [1, seqLen], 'int32');

      const logits = model.predict(inputTensor); // shape [1, vocab]
      // get logits array
      const logitsData = await logits.data();
      // sample next token id
      const nextId = sampleFromLogits(logitsData, temperature);

      generated.push(nextId);

      inputTensor.dispose();
      logits.dispose();

      // allow UI update
      await tf.nextFrame();
    }

    // decode generated sequence to text using tokenizer
    const out = global.tk.decode(generated, { skipSpecial: true });
    return out;
  }

  // export API to global
  global.AIModel = {
    buildModel,
    trainOnText,
    generateText,
    getModel,
    setModel,
    getConfig: ()=>config
  };
})(window);