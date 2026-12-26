/* PawFund AI — 100% Client-Side Dual-Model ML Engine ($0.00 Server Inference) */
(function () {
  "use strict";

  let ARTIFACT = null;
  let activeFlags = {
    "Subject Focus": 0, "Eyes": 1, "Face": 1, "Near": 1,
    "Action": 0, "Accessory": 0, "Group": 0, "Collage": 0,
    "Human": 0, "Occlusion": 0, "Info": 0, "Blur": 0
  };
  let userTwinImage = null;
  let shelterImages = {};

  const $ = (id) => document.getElementById(id);

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function evalTree(node, row) {
    while (node.v === undefined) {
      node = row[node.f] <= node.t ? node.l : node.r;
    }
    return node.v;
  }

  function buildAdoptVector(p) {
    const isDog = p.type === 1 ? 1 : 0;
    const age = Math.max(0, Math.min(240, Number(p.age) || 0));
    const logAge = Math.log1p(age);
    const isBaby = age <= 3 ? 1 : 0;
    const isAdult = age >= 12 ? 1 : 0;
    const isSenior = age >= 48 ? 1 : 0;

    const isMixed = p.breedMode === "mixed" ? 1 : 0;
    const hasBreed2 = p.hasBreed2 ? 1 : 0;
    const isPurePed = p.breedMode === "pure" ? 1 : 0;

    const genderFemale = p.gender === 2 ? 1 : 0;
    const genderMixed = p.gender === 3 ? 1 : 0;
    const matSize = Number(p.maturitySize) || 2;
    const furLen = Number(p.furLength) || 1;
    const isDark = p.isDarkColor !== undefined ? p.isDarkColor : 1;
    const nColors = Number(p.nColors) || 2;

    const vacYes = p.vac === 1 ? 1 : 0;
    const dewormYes = p.deworm === 1 ? 1 : 0;
    const sterilYes = p.steril === 1 ? 1 : 0;
    const medUnknown = (p.vac === 3 ? 1 : 0) + (p.deworm === 3 ? 1 : 0) + (p.steril === 3 ? 1 : 0);
    const healthIssue = p.health > 1 ? 1 : 0;

    const qty = Math.max(1, Math.min(20, Number(p.qty) || 1));
    const logQty = Math.log1p(qty);
    const isLitter = qty > 1 ? 1 : 0;

    const fee = Math.max(0, Math.min(3000, Number(p.fee) || 0));
    const logFee = Math.log1p(fee);
    const hasFee = fee > 0 ? 1 : 0;

    const photos = Math.max(0, Math.min(30, Number(p.photos) || 0));
    const logPhotos = Math.log1p(photos);
    const zeroPhotos = photos === 0 ? 1 : 0;
    const hasVideo = p.videoAmt > 0 ? 1 : 0;

    const nm = String(p.name || "").trim().toLowerCase();
    const badNames = new Set(["", "no name", "no name yet", "unnamed", "none", "puppy", "kitten", "puppies", "kittens"]);
    const hasProperName = badNames.has(nm) ? 0 : 1;

    const desc = String(p.desc || "");
    const descLen = Math.min(3000, desc.length);
    const logDescLen = Math.log1p(descLen);
    const shortDesc = descLen < 60 ? 1 : 0;
    const descUrgent = /urgent|rescue|stray|abandon|shelter|foster|help/i.test(desc) ? 1 : 0;

    const st = Number(p.state) || 41326;
    return [
      isDog, age, logAge, isBaby, isAdult, isSenior,
      isMixed, hasBreed2, isPurePed,
      genderFemale, genderMixed, matSize, furLen, isDark, nColors,
      vacYes, dewormYes, sterilYes, medUnknown, healthIssue,
      logQty, isLitter, logFee, hasFee,
      photos, logPhotos, zeroPhotos, hasVideo,
      hasProperName, logDescLen, shortDesc, descUrgent,
      st === 41326 ? 1 : 0, st === 41401 ? 1 : 0, st === 41327 ? 1 : 0, st === 41336 ? 1 : 0
    ];
  }

  function predictAdoptUrgency(profile) {
    const x = buildAdoptVector(profile);
    const m = ARTIFACT.adopt_model;
    let z = m.lr.intercept;
    for (let i = 0; i < x.length; i++) {
      const scaled = (x[i] - m.lr.mean[i]) / (m.lr.scale[i] || 1);
      z += scaled * m.lr.coef[i];
    }
    const pLR = sigmoid(z);
    let rawLgb = 0;
    for (let t = 0; t < m.lgb_trees.length; t++) {
      rawLgb += evalTree(m.lgb_trees[t], x);
    }
    const pLGB = sigmoid(rawLgb);
    const prob = m.ensemble_weights.lr * pLR + m.ensemble_weights.lgb * pLGB;
    return { prob, pLR, pLGB };
  }

  function predictPawpularity(flags) {
    const pm = ARTIFACT.paw_model;
    const base = pm.flags.map((f) => Number(flags[f]) || 0);
    const interactions = [
      (flags["Eyes"] || 0) * (flags["Face"] || 0),
      (flags["Blur"] || 0) * (flags["Eyes"] || 0),
      (flags["Human"] || 0) * (flags["Occlusion"] || 0),
      (flags["Group"] || 0) * (flags["Near"] || 0),
      (flags["Collage"] || 0) * (flags["Info"] || 0),
      (flags["Subject Focus"] || 0) * (flags["Near"] || 0)
    ];
    const vec = base.concat(interactions);
    let score = pm.intercept;
    for (let i = 0; i < vec.length; i++) {
      score += vec[i] * pm.coef[i];
    }
    return Math.max(1, Math.min(100, score));
  }

  function analyzeImageElement(img) {
    const canvas = $("analysisCanvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const W = 180, H = 180;
    canvas.width = W;
    canvas.height = H;
    ctx.drawImage(img, 0, 0, W, H);
    const data = ctx.getImageData(0, 0, W, H).data;

    const gray = new Float32Array(W * H);
    let lumSum = 0;
    for (let i = 0; i < W * H; i++) {
      const g = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
      gray[i] = g;
      lumSum += g;
    }
    const meanLum = lumSum / (W * H);

    let lapSum = 0, lapSq = 0, count = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const idx = y * W + x;
        const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - W] + gray[idx + W];
        lapSum += lap;
        lapSq += lap * lap;
        count++;
      }
    }
    const lapMean = lapSum / count;
    const lapVar = (lapSq / count) - lapMean * lapMean;

    let cSum = 0, cCnt = 0, bSum = 0, bCnt = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const inCenter = x > W * 0.25 && x < W * 0.75 && y > H * 0.25 && y < H * 0.75;
        if (inCenter) { cSum += gray[y * W + x]; cCnt++; }
        else { bSum += gray[y * W + x]; bCnt++; }
      }
    }
    const contrast = Math.abs((cSum / cCnt) - (bSum / bCnt));

    const isBlurry = lapVar < 110;
    $("cmSharp").textContent = Math.round(lapVar) + " (" + (isBlurry ? "Blurry" : "Sharp") + ")";
    $("cmLum").textContent = Math.round(meanLum) + "/255 (" + (meanLum < 65 ? "Dark" : meanLum > 205 ? "Overlit" : "Balanced") + ")";
    $("cmContrast").textContent = contrast.toFixed(1) + " (" + (contrast > 16 ? "Strong" : "Flat") + ")";
    $("outCanvasFlag").textContent = isBlurry
      ? "Canvas detected blur → auto-flagged Blur (-3.63 pts)"
      : "Canvas verified sharp focus & balanced lighting";

    activeFlags["Blur"] = isBlurry ? 1 : 0;
    renderFlagsGrid();
    runStudioInference();
  }

  function readStudioProfile() {
    return {
      name: $("inName").value || "Shelter Pet",
      type: Number($("inType").value),
      age: Number($("inAge").value),
      state: Number($("inState").value),
      breedMode: $("inBreed").value,
      gender: Number($("inGender").value),
      photos: Number($("inPhotos").value),
      fee: Number($("inFee").value),
      vac: Number($("inVac").value),
      deworm: Number($("inVac").value),
      steril: Number($("inSteril").value),
      health: Number($("inHealth").value),
      qty: Number($("inQty").value),
      desc: $("inDesc").value,
      videoAmt: 0,
      maturitySize: 2,
      furLength: 1
    };
  }

  function runStudioInference() {
    if (!ARTIFACT) return;
    const t0 = performance.now();
    const prof = readStudioProfile();
    const { prob, pLR, pLGB } = predictAdoptUrgency(prof);
    const paw = predictPawpularity(activeFlags);
    const elapsed = (performance.now() - t0).toFixed(2);

    $("lblPhotos").textContent = prof.photos;
    $("lblFee").textContent = prof.fee;
    $("inferLatency").textContent = elapsed + " ms";

    const pct = (prob * 100).toFixed(1);
    $("outUrgency").textContent = pct + "%";
    $("urgencyBar").style.width = Math.min(100, prob * 100) + "%";
    $("outEnsembleSplit").textContent = "LR: " + (pLR * 100).toFixed(1) + "% · LGB(45t): " + (pLGB * 100).toFixed(1) + "%";

    const tierEl = $("outTier");
    if (prob >= 0.42) {
      tierEl.textContent = "CRITICAL URGENCY · TOP 20% TRIAGE";
      tierEl.className = "tier-badge";
    } else if (prob >= 0.28) {
      tierEl.textContent = "ELEVATED RISK · PRIORITY BOOST";
      tierEl.className = "tier-badge neutral";
    } else {
      tierEl.textContent = "STANDARD QUEUE · ON TRACK";
      tierEl.className = "tier-badge sage";
    }

    $("outPaw").textContent = paw.toFixed(1);
    $("pawBar").style.width = Math.min(100, paw) + "%";
    const diff = paw - ARTIFACT.meta.paw_mean;
    $("outPawDelta").textContent = (diff >= 0 ? "+" : "") + diff.toFixed(1) + " vs. 9,912-photo mean (" + ARTIFACT.meta.paw_mean + ")";

    const upgrades = [];
    if (prof.photos < 5) {
      const pMore = predictAdoptUrgency(Object.assign({}, prof, { photos: 6 })).prob;
      const drop = (prob - pMore) * 100;
      if (drop > 0.4) {
        upgrades.push({ text: "Upload 6 crisp photos (currently " + prof.photos + ")", delta: "−" + drop.toFixed(1) + " pts >100d risk" });
      }
    }
    if (activeFlags["Blur"] === 1) {
      upgrades.push({ text: "Retake sharp, non-blurry lead photo (p=0.019)", delta: "+3.63 Pawpularity" });
    }
    if (activeFlags["Face"] === 0) {
      upgrades.push({ text: "Frame pet's face clearly in natural daylight", delta: "+2.35 Pawpularity" });
    }
    if (prof.steril !== 1) {
      const pSt = predictAdoptUrgency(Object.assign({}, prof, { steril: 1, vac: 1, deworm: 1 })).prob;
      const d = (prob - pSt) * 100;
      upgrades.push({ text: "Sponsor full vet readiness (vaccine + sterilization)", delta: d > 0 ? "−" + d.toFixed(1) + " pts risk" : "+Adopter trust" });
    }
    if (prof.desc.length < 180) {
      const pDesc = predictAdoptUrgency(Object.assign({}, prof, { desc: prof.desc + " Gentle, house-trained, vaccinated, friendly with families and ready for foster or forever adoption in Malaysia." })).prob;
      const d = (prob - pDesc) * 100;
      upgrades.push({ text: "Expand bio to 200+ chars with temperament notes", delta: d > 0.2 ? "−" + d.toFixed(1) + " pts risk" : "+Listing clarity" });
    }
    if (upgrades.length === 0) {
      upgrades.push({ text: "Listing is well-optimized—ready for Twin Card sponsor boost!", delta: "Top decile" });
    }

    $("upgradeList").innerHTML = upgrades.slice(0, 4).map((u) =>
      "<li><span>" + u.text + "</span><span class='action-delta'>" + u.delta + "</span></li>"
    ).join("");

    const needsVet = prof.steril !== 1 || prof.vac !== 1 || prof.health > 1;
    const goalUsd = needsVet ? 75 : 40;
    const goalRm = Math.round(goalUsd * 4.45);
    const speciesWord = prof.type === 1 ? "dog" : "cat";
    $("campGoal").textContent = "Goal: $" + goalUsd + " (RM " + goalRm + ")";
    $("campTitle").textContent = "Sponsor " + prof.name + ": Beat the 100-Day Shelter Cliff";
    $("campCopy").textContent = prof.name + " (" + prof.age + "m " + speciesWord + ") carries a " + pct + "% ML-predicted risk of staying unadopted past 100 days. Micro-donations fund verified medical readiness and high-Pawpularity listing upgrades at $0.00 platform overhead.";
    $("campMilestones").innerHTML =
      "<div class='ms-pill'><strong>$10 · RM 45</strong>7 days nutrition &amp; deworming</div>" +
      "<div class='ms-pill'><strong>$25 · RM 110</strong>Core vaccination + clinic check</div>" +
      "<div class='ms-pill'><strong>$" + (goalUsd - 35) + " · RM " + Math.round((goalUsd - 35) * 4.45) + "</strong>" + (needsVet ? "Sterilization &amp; foster kit" : "Foster bridge &amp; adoption kit") + "</div>";
  }

  function renderFlagsGrid() {
    const grid = $("flagsGrid");
    const lifts = {};
    ARTIFACT.paw_model.marginal_effects.forEach((e) => { lifts[e.flag] = e.partial_lift; });

    grid.innerHTML = ARTIFACT.paw_model.flags.map((flag) => {
      const on = activeFlags[flag] === 1;
      const lift = lifts[flag] || 0;
      const isNeg = lift < -0.5;
      const sign = lift >= 0 ? "+" : "";
      return "<button type='button' class='flag-btn " + (on ? "active " : "") + (on && isNeg ? "warn" : "") + "' data-flag='" + flag + "'>" +
        "<span>" + flag + "</span><span class='flag-lift'>" + sign + lift.toFixed(1) + "</span></button>";
    }).join("");

    grid.querySelectorAll(".flag-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const f = btn.dataset.flag;
        activeFlags[f] = activeFlags[f] ? 0 : 1;
        renderFlagsGrid();
        runStudioInference();
      });
    });
  }

  function loadPetIntoStudio(pet) {
    $("inName").value = pet.name;
    $("inType").value = String(pet.type_code);
    $("inAge").value = String(pet.age_months);
    $("inState").value = [41326, 41401, 41327, 41336].includes(pet.state_id) ? String(pet.state_id) : "41330";
    $("inBreed").value = (pet.breed1 === 307 || pet.breed1 === 266 || pet.breed2 > 0) ? "mixed" : "pure";
    $("inGender").value = String(pet.gender_code);
    $("inPhotos").value = String(Math.min(10, pet.photo_amt));
    $("inFee").value = String(Math.min(500, pet.fee));
    $("inVac").value = String(pet.vaccinated);
    $("inSteril").value = String(pet.sterilized);
    $("inHealth").value = String(pet.health);
    $("inQty").value = String(Math.min(12, pet.quantity));
    $("inDesc").value = pet.description;
    $("canvasStatus").textContent = "Analyzing real PetFinder.my photo for " + pet.name + " (local Canvas)";
    if (shelterImages[pet.pet_id]) {
      analyzeImageElement(shelterImages[pet.pet_id]);
    } else {
      runStudioInference();
    }
    $("studio").scrollIntoView({ behavior: "smooth" });
  }

  function renderRescueQueue() {
    const grid = $("petQueueGrid");
    grid.innerHTML = ARTIFACT.showcase_pets.map((pet, idx) => {
      const prof = {
        name: pet.name, type: pet.type_code, age: pet.age_months, state: pet.state_id,
        breedMode: (pet.breed1 === 307 || pet.breed1 === 266 || pet.breed2 > 0) ? "mixed" : "pure",
        hasBreed2: pet.breed2 > 0, gender: pet.gender_code, maturitySize: pet.maturity_size,
        furLength: pet.fur_length, isDarkColor: [1, 2].includes(pet.color1) ? 1 : 0,
        nColors: (pet.color1 > 0 ? 1 : 0) + (pet.color2 > 0 ? 1 : 0) + (pet.color3 > 0 ? 1 : 0),
        vac: pet.vaccinated, deworm: pet.dewormed, steril: pet.sterilized, health: pet.health,
        qty: pet.quantity, fee: pet.fee, photos: pet.photo_amt, videoAmt: pet.video_amt, desc: pet.description
      };
      const liveProb = predictAdoptUrgency(prof).prob;
      const pct = (liveProb * 100).toFixed(1);
      const isCrit = liveProb >= 0.42;
      return "<article class='pet-card'>" +
        "<div class='pet-img-wrap'><img src='" + pet.image + "' alt='" + pet.name + "' loading='lazy' />" +
        "<div class='pet-urgency-tag " + (isCrit ? "critical" : "") + "'>URGENCY " + pct + "%</div></div>" +
        "<div class='pet-body'>" +
        "<div class='pet-title-row'><div class='pet-name'>" + pet.name + "</div><span class='mono' style='font-size:12px;color:var(--muted);'>" + pet.age_months + "m · " + pet.type + "</span></div>" +
        "<div class='pet-meta'>" + pet.breed + " · " + pet.state + " · " + pet.photo_amt + " photo" + (pet.photo_amt === 1 ? "" : "s") + "</div>" +
        "<p class='pet-desc'>" + pet.description + "</p>" +
        "<div class='pet-foot'><button type='button' class='btn btn-primary btn-sm' data-load-pet='" + idx + "'>Inspect in Studio</button>" +
        "<button type='button' class='btn btn-secondary btn-sm' data-twin-pet='" + idx + "'>Match Twin</button></div></div></article>";
    }).join("");

    grid.querySelectorAll("[data-load-pet]").forEach((btn) => {
      btn.addEventListener("click", () => loadPetIntoStudio(ARTIFACT.showcase_pets[Number(btn.dataset.loadPet)]));
    });
    grid.querySelectorAll("[data-twin-pet]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pet = ARTIFACT.showcase_pets[Number(btn.dataset.twinPet)];
        $("twinSpecies").value = pet.type;
        renderTwinCard(pet);
        $("twin").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  function getMatchedShelterPet() {
    const sp = $("twinSpecies").value;
    const matches = ARTIFACT.showcase_pets.filter((p) => p.type === sp);
    return matches[0] || ARTIFACT.showcase_pets[0];
  }

  function renderTwinCard(forcedPet) {
    if (!ARTIFACT) return;
    const pet = forcedPet || getMatchedShelterPet();
    const userName = $("twinUserName").value.trim() || "Mochi";
    const tier = Number($("twinTier").value);
    const netUsd = (tier * 0.88).toFixed(2);
    const urgPct = (pet.oof_urgency * 100).toFixed(1);

    $("twinMatchInfo").innerHTML =
      "<strong>Matched High-Urgency Shelter Twin:</strong> " + pet.name + " (" + pet.age_months + "m " + pet.breed + ", " + pet.state + ") — " +
      "<span class='mono accent-terra'>" + urgPct + "% &gt;100d stay risk</span>.<br/>" +
      "Simulated $" + tier + ".00 contribution routes <strong>$" + netUsd + " net</strong> to verified shelter care ($0.00 hosting/AI fee).";

    const c = $("twinCanvas");
    const ctx = c.getContext("2d");
    const W = c.width, H = c.height;

    ctx.fillStyle = "#161614";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "#33322D";
    ctx.lineWidth = 2;
    ctx.strokeRect(20, 20, W - 40, H - 40);

    ctx.fillStyle = "#C85A32";
    ctx.font = "600 14px 'JetBrains Mono', monospace";
    ctx.fillText("PAWFUND AI  ·  RESCUER TWIN IMPACT CARD  ·  PETFINDER.MY", 44, 58);

    ctx.fillStyle = "#F6F5F0";
    ctx.font = "400 36px 'Instrument Serif', Georgia, serif";
    ctx.fillText(userName + " just sponsored " + pet.name + "'s rescue", 44, 106);

    const drawCover = (img, x, y, w, h, fallbackLabel) => {
      ctx.save();
      ctx.fillStyle = "#24231F";
      ctx.fillRect(x, y, w, h);
      if (img && img.complete && img.naturalWidth > 0) {
        const ir = img.naturalWidth / img.naturalHeight;
        const fr = w / h;
        let sx = 0, sy = 0, sw = img.naturalWidth, sh = img.naturalHeight;
        if (ir > fr) { sw = sh * fr; sx = (img.naturalWidth - sw) / 2; }
        else { sh = sw / fr; sy = (img.naturalHeight - sh) / 2; }
        ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
      } else {
        ctx.fillStyle = "#9E9B90";
        ctx.font = "500 15px 'Plus Jakarta Sans', sans-serif";
        ctx.fillText(fallbackLabel, x + 24, y + h / 2);
      }
      ctx.strokeStyle = "#3A3934";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, w, h);
      ctx.restore();
    };

    const fallbackPet = ARTIFACT.showcase_pets[ARTIFACT.showcase_pets.length - 1];
    const userImg = userTwinImage || shelterImages[fallbackPet.pet_id];
    const shelImg = shelterImages[pet.pet_id];
    drawCover(userImg, 44, 132, 388, 286, "Upload your pet photo");
    drawCover(shelImg, 468, 132, 388, 286, pet.name);

    ctx.fillStyle = "rgba(22,22,20,0.85)";
    ctx.fillRect(58, 146, 185, 30);
    ctx.fillStyle = "#F6F5F0";
    ctx.font = "600 12px 'JetBrains Mono', monospace";
    ctx.fillText("SUPPORTER: " + userName.toUpperCase(), 68, 165);

    ctx.fillStyle = "#C85A32";
    ctx.fillRect(482, 146, 232, 30);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText("SHELTER TWIN: " + pet.name.toUpperCase() + " (" + urgPct + "%)", 492, 165);

    ctx.fillStyle = "#201F1B";
    ctx.fillRect(44, 438, W - 88, 58);
    ctx.strokeStyle = "#33322D";
    ctx.strokeRect(44, 438, W - 88, 58);

    ctx.fillStyle = "#F6F5F0";
    ctx.font = "600 15px 'Plus Jakarta Sans', sans-serif";
    ctx.fillText("$" + tier + ".00 Impact Pledge  →  $" + netUsd + " Net to Verified Shelter (" + pet.state + ")", 62, 466);
    ctx.fillStyle = "#9E9B90";
    ctx.font = "400 12px 'JetBrains Mono', monospace";
    ctx.fillText("100% Browser ML · $0.00 Hosting/AI Overhead · pawfund-ai.pages.dev", 62, 486);
  }

  function updateEconomics() {
    const mau = Number($("inMau").value);
    const conv = Number($("inConv").value);
    const avg = Number($("inAvg").value);

    $("lblMau").textContent = mau.toLocaleString();
    $("lblConv").textContent = conv.toFixed(1) + "%";
    $("lblAvg").textContent = "$" + avg.toFixed(2);

    const payers = Math.round(mau * (conv / 100));
    const gross = payers * avg;
    const fee = payers * (avg * 0.034 + 0.30);
    const net = Math.max(0, gross - fee);
    const margin = gross > 0 ? (net / gross) * 100 : 0;

    $("tblFee").textContent = "$" + fee.toFixed(2);
    $("econGross").textContent = "$" + Math.round(gross).toLocaleString();
    $("econNet").textContent = "$" + Math.round(net).toLocaleString();
    $("econMargin").textContent = margin.toFixed(1) + "%";

    const vaccines = Math.max(1, Math.round(net / 10));
    const meals = Math.max(1, Math.round(net / 3));
    $("econEquiv").textContent = "At " + mau.toLocaleString() + " MAU (" + payers.toLocaleString() + " supporters/mo), PawFund AI routes $" + Math.round(net).toLocaleString() + "/mo net to shelters—funding ~" + vaccines.toLocaleString() + " clinic vaccinations or ~" + meals.toLocaleString() + " rescue meal-days with $0.00 server/AI burn.";
  }

  async function init() {
    try {
      const res = await fetch("model_weights.json");
      ARTIFACT = await res.json();

      $("engineStatus").innerHTML = "<span class='dot'></span><span>ML Ready · 20.0 KB Local</span>";
      $("kpiAuc").textContent = ARTIFACT.meta.cv_metrics.adopt_browser_ensemble.roc_auc.toFixed(4);
      $("kpiLift").textContent = ARTIFACT.meta.cv_metrics.adopt_browser_ensemble.top20_lift.toFixed(2) + "×";

      await Promise.all(ARTIFACT.showcase_pets.map((pet) => new Promise((resolve) => {
        const img = new Image();
        img.onload = () => { shelterImages[pet.pet_id] = img; resolve(); };
        img.onerror = () => resolve();
        img.src = pet.image;
      })));

      renderFlagsGrid();
      renderRescueQueue();

      const first = ARTIFACT.showcase_pets[0];
      if (first) {
        $("inName").value = first.name;
        $("inType").value = String(first.type_code);
        $("inAge").value = String(first.age_months);
        $("inPhotos").value = String(Math.min(10, first.photo_amt));
        $("inVac").value = String(first.vaccinated);
        $("inSteril").value = String(first.sterilized);
        $("inDesc").value = first.description;
        if (shelterImages[first.pet_id]) analyzeImageElement(shelterImages[first.pet_id]);
      }

      runStudioInference();
      renderTwinCard();
      updateEconomics();

      ["inName","inType","inAge","inState","inBreed","inGender","inPhotos","inFee","inVac","inSteril","inHealth","inQty","inDesc"].forEach((id) => {
        $(id).addEventListener("input", runStudioInference);
        $(id).addEventListener("change", runStudioInference);
      });

      $("photoUpload").addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
          $("canvasStatus").textContent = "Analyzed '" + file.name + "' locally · 0 bytes uploaded";
          analyzeImageElement(img);
          URL.revokeObjectURL(url);
        };
        img.src = url;
      });

      $("btnCopyCampaign").addEventListener("click", () => {
        const text = [$("campTitle").textContent, $("campCopy").textContent, $("campGoal").textContent].join("\n") + " — via PawFund AI (pawfund-ai.pages.dev)";
        if (navigator.clipboard) navigator.clipboard.writeText(text).catch(() => {});
        $("campFeedback").textContent = "Campaign pitch copied to clipboard—ready for WhatsApp, X, or PetFinder.my!";
      });

      $("btnSimSponsor").addEventListener("click", () => {
        $("campFeedback").textContent = "Simulated $10 (RM 45) milestone pledge recorded (Demo Mode — $0.00 charged). Net to verified shelter: $8.80.";
      });

      ["twinUserName", "twinSpecies", "twinTier"].forEach((id) => {
        $(id).addEventListener("input", () => renderTwinCard());
        $(id).addEventListener("change", () => renderTwinCard());
      });

      $("twinPhotoInput").addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
          userTwinImage = img;
          renderTwinCard();
          URL.revokeObjectURL(url);
        };
        img.src = url;
      });

      $("btnSimCheckout").addEventListener("click", () => {
        const tier = Number($("twinTier").value);
        $("twinFeedback").textContent = "Simulated $" + tier + ".00 checkout complete (Hackathon Demo — zero real charge). Your Rescuer Twin PNG is ready to download!";
      });

      $("btnDownloadCard").addEventListener("click", () => {
        const a = document.createElement("a");
        a.download = "pawfund-twin-" + ($("twinUserName").value || "pet").toLowerCase().replace(/[^a-z0-9]/g, "") + ".png";
        a.href = $("twinCanvas").toDataURL("image/png");
        a.click();
        $("twinFeedback").textContent = "Downloaded high-resolution Rescuer Twin Card PNG!";
      });

      ["inMau", "inConv", "inAvg"].forEach((id) => {
        $(id).addEventListener("input", updateEconomics);
      });
    } catch (err) {
      $("engineStatus").innerHTML = "<span class='dot' style='background:var(--terra)'></span><span>Model Load Error</span>";
      console.error("PawFund AI init error:", err);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
