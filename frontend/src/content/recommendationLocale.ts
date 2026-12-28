import type { Language } from '../lib/language';

type EnglishItem = {
  name: string;
  headline: string;
  baseAdviceSource: string;
  baseAdvice: string;
  avoid: string;
  caution: string;
  why: string;
  endOfUse: string;
  steps: string[];
};

type AdviceContext = {
  answers?: Record<string, string>;
  safetyOverride?: boolean;
};

const englishItems: Record<string, EnglishItem> = {
  plastic_bottle: {
    name: 'Plastic drink bottle',
    headline: 'Guidance for a plastic drink bottle',
    baseAdviceSource: 'Đổ hết nước, làm sạch sơ bộ nếu cần, để ráo; gom riêng với nhựa khô và chuyển đến nơi nhận phù hợp.',
    baseAdvice: 'Empty the bottle, rinse lightly if needed, let it drain, and collect it with dry plastics for an accepted collection route.',
    avoid: 'Do not burn it or mix it with organic waste.',
    caution: 'Do not handle a chemical bottle as an ordinary drink bottle.',
    why: 'Clean, separately collected bottles are easier for facilities to sort. Keep the identification label if needed and ask whether caps should stay on or be separated.',
    endOfUse: 'When no longer needed, empty and flatten it if accepted, then keep it with dry plastic bottles.',
    steps: [
      'Check the base and body for cracks or residue, and consider what the bottle previously contained.',
      'If it is a clean, undamaged drink bottle with no unusual contents, limited reuse may be suitable; do not use it long-term for hot contents unless the manufacturer permits it.',
      'When no longer needed, empty and flatten it if accepted, then keep it with dry plastic bottles.',
    ],
  },
  plastic_cap: {
    name: 'Plastic bottle cap',
    headline: 'Guidance for a plastic bottle cap',
    baseAdviceSource: 'Gom nắp sạch, khô; hỏi nơi thu gom có nhận nắp rời không.',
    baseAdvice: 'Collect clean, dry caps and ask whether your local collector accepts them separately.',
    avoid: 'Do not leave small caps in the environment.',
    caution: 'Whether to keep or separate the cap depends on the receiving facility.',
    why: 'Small caps can be lost during sorting. Some facilities want them left on bottles, while others ask for them to be separated.',
    endOfUse: 'If discarding it, collect small caps in a clean container and ask whether loose caps are accepted.',
    steps: [
      'Check for a tamper ring, rubber liner, or grease.',
      'If clean and still fitting properly, use it with a suitable bottle; do not use an unknown cap to seal a chemical container.',
      'If discarding it, collect small caps in a clean container and ask whether loose caps are accepted.',
    ],
  },
  plastic_cup: {
    name: 'Single-use plastic cup',
    headline: 'Guidance for a single-use plastic cup',
    baseAdviceSource: 'Đổ hết đồ uống, rửa sạch nếu thuận tiện và gom riêng khi đơn vị thu gom tiếp nhận.',
    baseAdvice: 'Empty the drink, rinse if practical, and collect separately only if your waste collector accepts this cup type.',
    avoid: 'Do not assume every plastic cup is recyclable.',
    caution: 'Coatings, labels, and drink residue may affect whether the cup can be recovered.',
    why: 'Emptying the cup helps avoid contaminating a whole batch. PP, PET, and PS cups may have different collection routes; a resin symbol does not guarantee local recycling.',
    endOfUse: 'Empty it, remove toppings, and separate the straw and film lid where possible; recycle only if the collector accepts this cup type.',
    steps: [
      'Check the cup base, film lid, straw, and any remaining drink.',
      'If clean and intact, it may be reused for a dry, non-food purpose that does not involve hot contents.',
      'Empty it, remove toppings, and separate the straw and film lid where possible; recycle only if the collector accepts this cup type.',
    ],
  },
  plastic_bag: {
    name: 'Shopping bag',
    headline: 'Guidance for a shopping bag',
    baseAdviceSource: 'Tái sử dụng túi còn sạch và nguyên vẹn; nếu bỏ đi hãy giữ khô, hỏi điểm nhận nhựa mềm.',
    baseAdvice: 'Reuse a clean, intact bag. If discarding it, keep it dry and check for a soft-plastic collection point.',
    avoid: 'Do not burn the bag or let it escape into the environment.',
    caution: 'Not every collector accepts soft plastic film.',
    why: 'Soft bags often need a separate collection route; do not assume they follow the route for rigid plastic bottles. Reusing a bag can reduce demand for new ones.',
    endOfUse: 'If torn, fold it and look for a verified soft-plastic collection point; otherwise follow local residual-waste guidance.',
    steps: [
      'Check whether the bag is torn, damp, food-soiled, or contaminated with chemicals.',
      'If dry, clean, and intact, reuse it for dry goods or light waste.',
      'If torn, fold it and look for a verified soft-plastic collection point; otherwise follow local residual-waste guidance.',
    ],
  },
  plastic_wrap: {
    name: 'Food wrap',
    headline: 'Guidance for food wrap',
    baseAdviceSource: 'Nếu đã sử dụng, gom gọn vào rác còn lại theo quy định địa phương.',
    baseAdvice: 'After use, gather it and put it in residual waste according to local rules.',
    avoid: 'Do not assume used food wrap can be recycled.',
    caution: 'Thin film with food residue is difficult for ordinary recovery systems to accept.',
    why: 'Thin film easily collects contaminants and is difficult to recover in mixed-waste streams. Ask about a dedicated film program if the wrap is clean packaging film.',
    endOfUse: 'Remove visible food if safe and practical, bundle the used wrap, and use residual waste when no clean-film collection point is available.',
    steps: [
      'Check for grease, food residue, or excessive stretching.',
      'Wrap that touched food is difficult to reuse hygienically; consider reducing its use next time.',
      'Remove visible food if safe and practical, bundle the used wrap, and use residual waste when no clean-film collection point is available.',
    ],
  },
  foam_box: {
    name: 'Foam food container',
    headline: 'Guidance for a foam food container',
    baseAdviceSource: 'Đổ bỏ thức ăn thừa và xử lý theo dòng rác còn lại nếu không có chương trình thu hồi xốp riêng.',
    baseAdvice: 'Remove leftover food and use residual waste if there is no separate foam recovery program.',
    avoid: 'Do not burn it or reuse a deformed foam container for hot food.',
    caution: 'Foam collection options vary by location.',
    why: 'Loose foam beads can spread into the environment. Some programs accept clean packaging foam, while food containers often do not meet their requirements.',
    endOfUse: 'Remove food, fold or stack it if practical, and use residual waste unless a collector accepts clean EPS.',
    steps: [
      'Check for grease, sauce, or broken pieces that could release foam beads.',
      'Avoid reusing a foam container that held hot food or is damaged.',
      'Remove food, fold or stack it if practical, and use residual waste unless a collector accepts clean EPS.',
    ],
  },
  straw: {
    name: 'Single-use straw',
    headline: 'Guidance for a single-use straw',
    baseAdviceSource: 'Gom ống hút đã sử dụng theo dòng rác còn lại nếu nơi thu gom không có hướng dẫn khác.',
    baseAdvice: 'Put used straws in residual waste unless your local collector gives different instructions.',
    avoid: 'Do not flush it down a drain or release it into the environment.',
    caution: 'Small straws are generally difficult to collect for recycling.',
    why: 'Small, lightweight items easily escape material recovery. A coated paper straw should not automatically be treated as recyclable or compostable office paper.',
    endOfUse: 'Remove it from the cup, empty it, and put it in residual waste; look up a separate route for metal straws.',
    steps: [
      'Check whether the straw is plastic, paper, or metal; this entry covers common plastic straws.',
      'Do not share or pass on a used drinking straw.',
      'Remove it from the cup, empty it, and put it in residual waste; look up a separate route for metal straws.',
    ],
  },
  paper_sheet: {
    name: 'Office paper',
    headline: 'Guidance for printed and writing paper',
    baseAdviceSource: 'Giữ giấy sạch khô, loại ghim nếu nơi nhận yêu cầu, gom riêng với giấy tái chế.',
    baseAdvice: 'Keep paper clean and dry, remove staples if required, and collect it with recyclable paper.',
    avoid: 'Do not mix clean paper with wet waste.',
    caution: 'Coated or chemically contaminated paper needs separate review.',
    why: 'Clean paper has recovery value and should not contaminate other paper. Ask the receiving facility about staples when handling larger quantities.',
    endOfUse: 'Bundle clean, dry paper; remove dirty sections and cover or destroy sensitive information before collection.',
    steps: [
      'Check that the paper is dry and free of plastic tape, clips, and personal information.',
      'Reuse blank sides as scrap paper or print double-sided when appropriate.',
      'Bundle clean, dry paper; remove dirty sections and cover or destroy sensitive information before collection.',
    ],
  },
  cardboard: {
    name: 'Cardboard box',
    headline: 'Guidance for a cardboard box',
    baseAdviceSource: 'Làm rỗng, gấp phẳng và giữ khô để gom cùng giấy/bìa sạch.',
    baseAdvice: 'Empty, flatten, and keep it dry with clean paper and cardboard.',
    avoid: 'Do not mix oil-soaked or chemically contaminated cardboard with clean paper.',
    caution: 'Your collector may ask you to remove large pieces of tape and labels.',
    why: 'Flat, dry cardboard is easier to store and recover. Separate any oil-soiled portion only when practical; handle the soiled section under local rules.',
    endOfUse: 'Remove packing material, peel off large tape strips if practical, flatten the box, and keep it dry before collection.',
    steps: [
      'Check for dampness, mold, grease, and foam packing material inside the box.',
      'If it is still sturdy, reuse it for storage, moving, or shipping.',
      'Remove packing material, peel off large tape strips if practical, flatten the box, and keep it dry before collection.',
    ],
  },
  newspaper: {
    name: 'Newspaper / magazine',
    headline: 'Guidance for newspapers and magazines',
    baseAdviceSource: 'Gom báo sạch khô, buộc hoặc xếp gọn và chuyển tới điểm nhận giấy.',
    baseAdvice: 'Bundle clean, dry newspapers and take them to a paper collection point.',
    avoid: 'Do not mix them with contaminated paper.',
    caution: 'Check with your collector before including glossy coated pages.',
    why: 'Recovering newsprint preserves usable paper fiber. Ordinary newsprint differs from thermal receipt paper, so do not mix them when unsure.',
    endOfUse: 'Bundle the papers, keep them dry, and pass them to a paper collector; check acceptance for glossy magazines.',
    steps: [
      'Remove any plastic outer bag and check whether pages have a heavy glossy coating.',
      'Reuse clean paper to protect dry items, wrap fragile objects, or for crafts.',
      'Bundle the papers, keep them dry, and pass them to a paper collector; check acceptance for glossy magazines.',
    ],
  },
  tissue: {
    name: 'Used tissue / paper towel',
    headline: 'Guidance for used tissues and paper towels',
    baseAdviceSource: 'Bỏ vào rác còn lại và gói kín khi đã dùng cho vệ sinh cá nhân.',
    baseAdvice: 'Put used tissues in residual waste and seal them when used for personal hygiene.',
    avoid: 'Do not collect them with recyclable office paper.',
    caution: 'Limit contact with soiled tissues, especially those contaminated with bodily fluids.',
    why: 'Short fibers and contamination make used tissues difficult to recycle. Composting depends on the local program and what the tissue contacted.',
    endOfUse: 'Put it in residual waste; if it may carry a contaminant or bodily fluid, seal it and follow local hygiene requirements.',
    steps: [
      'Determine whether it is clean and dry, food-soiled, or contaminated with bodily fluids.',
      'Used tissues are generally not suitable for hygienic reuse.',
      'Put it in residual waste; if it may carry a contaminant or bodily fluid, seal it and follow local hygiene requirements.',
    ],
  },
  paper_cup: {
    name: 'Plastic-lined paper cup',
    headline: 'Guidance for a plastic-lined paper cup',
    baseAdviceSource: 'Đổ hết chất lỏng; tra cứu nơi thu gom có nhận ly giấy tráng phủ không, nếu không thì theo rác còn lại.',
    baseAdvice: 'Empty it and check whether your collector accepts coated paper cups; otherwise follow local residual-waste guidance.',
    avoid: 'Do not assume it belongs in ordinary paper recycling.',
    caution: 'The plastic lining can make the cup difficult to process with paper.',
    why: 'The cup’s layered construction determines how it can be processed; its paper-like appearance is not enough to identify the right stream.',
    endOfUse: 'Empty the drink, separate the lid and straw, and ask whether coated paper cups are accepted.',
    steps: [
      'Check the inner waterproof lining and separate plastic lid.',
      'If intact and clean, reuse it only within the manufacturer’s limits; it is not a durable cup.',
      'Empty the drink, separate the lid and straw, and ask whether coated paper cups are accepted.',
    ],
  },
  milk_carton: {
    name: 'Multilayer drink carton',
    headline: 'Guidance for a multilayer milk carton',
    baseAdviceSource: 'Làm rỗng; nếu có điểm nhận bao bì đa lớp thì chuyển tới đó, còn không theo hướng dẫn địa phương.',
    baseAdvice: 'Empty it; use a verified multilayer-packaging collection point if available, otherwise follow local rules.',
    avoid: 'Do not automatically sort it with ordinary cardboard or clean paper.',
    caution: 'Multilayer materials require a suitable collection and processing route.',
    why: 'Drink cartons usually combine paper with polymer and sometimes aluminum, so a dedicated processing route may be needed.',
    endOfUse: 'Empty and lightly rinse if practical, fold it, and look for a verified multilayer-carton collection program.',
    steps: [
      'Check that the carton is mostly empty and see whether it has an attached straw.',
      'Do not reuse a single-use drink carton for long-term food storage.',
      'Empty and lightly rinse if practical, fold it, and look for a verified multilayer-carton collection program.',
    ],
  },
  aluminum_can: {
    name: 'Aluminum drink can',
    headline: 'Guidance for an aluminum drink can',
    baseAdviceSource: 'Đổ sạch đồ uống, để ráo và gom riêng với lon kim loại thông thường.',
    baseAdvice: 'Empty the drink, let the can drain, and collect it separately with ordinary metal cans.',
    avoid: 'Do not crush a container that may still be pressurized.',
    caution: 'Check that no hazardous contents remain.',
    why: 'Aluminum is commonly recoverable when kept free of contamination. Do not treat an aerosol can like a drink can.',
    endOfUse: 'Empty and lightly rinse if practical, let it dry, and pass it separately to a metal collector.',
    steps: [
      'Check for liquid, torn sharp edges, and confirm that it is not a pressurized container.',
      'If repurposing it for crafts, handle sharp edges safely and do not use it for unsuitable food contact.',
      'Empty and lightly rinse if practical, let it dry, and pass it separately to a metal collector.',
    ],
  },
};

// Names for the other items CLIP can suggest. Their guidance stays at material-group level.
const englishItemNames: Record<string, string> = {
  takeout_plastic_box: 'Plastic takeout box',
  shampoo_bottle: 'Used shampoo bottle',
  yogurt_cup: 'Plastic yogurt cup',
  plastic_cutlery: 'Disposable plastic cutlery',
  metal_bottle_cap: 'Metal bottle cap',
  aluminum_foil: 'Aluminum foil',
  metal_cooking_pan: 'Old metal pot or pan',
  aluminum_food_tray: 'Aluminum food tray',
  paper_bag: 'Paper shopping bag',
  paper_pizza_box: 'Greasy pizza box',
  paper_egg_carton: 'Molded-paper egg carton',
  paper_book: 'Old book',
  plastic_sachet: 'Single-use sachet',
  medicine_blister: 'Empty medicine blister pack',
  glass_bottle: 'Glass bottle',
  glass_jar: 'Glass food jar',
  glass_cup: 'Drinking glass',
  broken_glass: 'Broken glass',
  banana_peel: 'Banana peel',
  fruit_peel: 'Fruit peel',
  leftover_food: 'Cooked leftovers',
  eggshell: 'Eggshell',
  coffee_grounds: 'Coffee grounds',
  organic_veg_scraps: 'Vegetable scraps',
  dry_leaves: 'Dry leaves',
  old_tshirt: 'Old clothing',
  denim_jeans: 'Old jeans',
  old_shoes: 'Old shoes',
  old_towel: 'Old towel',
  backpack: 'Old backpack or school bag',
  battery_aa: 'AA or rechargeable battery',
  battery_button: 'Button or coin battery',
  battery_vehicle: 'Vehicle battery',
  phone: 'Old or broken phone',
  charger: 'Charger and cable',
  powerbank: 'Broken power bank',
  lightbulb: 'Used light bulb',
  headphones: 'Broken headphones',
  computer_mouse: 'Broken computer mouse',
  aerosol_can: 'Aerosol can',
  cleaner_bleach: 'Leftover bleach or cleaner',
  paint_can: 'Leftover paint or solvent',
  medicine_expired: 'Expired medicine tablets',
  razor: 'Used razor blade',
  needle: 'Used needle',
  mask: 'Used face mask',
  diaper: 'Used diaper',
  ceramic_bowl: 'Broken ceramic bowl or plate',
  ceramic_mug: 'Chipped ceramic mug',
  bamboo_chopsticks: 'Disposable wooden chopsticks',
  wood_scraps: 'Wood scraps',
  rubber_slippers: 'Worn-out rubber or plastic slippers',
  rubber_gloves: 'Used rubber gloves',
  cigarette_butt: 'Cigarette butt',
};

const questions: Record<string, { label: string; options: Record<string, string> }> = {
  condition: { label: 'Is the item still usable?', options: { usable: 'Still usable', damaged: 'Damaged / no longer usable', unknown: 'Unknown' } },
  contamination: { label: 'Is the item dirty or contaminated?', options: { clean: 'Clean / ordinary residue only', food: 'Food or grease', hazardous: 'Chemicals / bodily fluids / unknown substance', unknown: 'Unsure' } },
  material: { label: 'Do you know what the lining is made of?', options: { coated_paper: 'Non-stick coated paper', plastic_film: 'Plastic film', unknown: 'Unknown' } },
  pressure: { label: 'Could the aerosol still be pressurized or contain chemicals?', options: { yes: 'Yes or unsure', no: 'Empty (per label)' } },
  sharp: { label: 'Is a dangerous sharp edge exposed?', options: { yes: 'Yes', no: 'No exposed sharp edge / protected' } },
  hot: { label: 'Is the cigarette fully extinguished and cool?', options: { yes: 'Fully cool', no: 'Not yet / unsure' } },
  battery_state: { label: 'Is the battery hot, smoking, swollen, leaking, damaged, or of unknown condition?', options: { active_incident: 'Unusually hot, smoking, or burning', damaged: 'Swollen, leaking, or damaged but not hot/smoking', unknown: 'Unknown condition', normal: 'No visible issue' } },
  bulb_type: { label: 'What type of light bulb is it?', options: { fluorescent: 'Fluorescent / compact fluorescent', led: 'LED', unknown: 'Unknown' } },
  chemical_state: { label: 'Could the container still hold chemicals or unknown contents?', options: { yes: 'Yes / unsure', no: 'Empty, but previously held chemicals' } },
  coating: { label: 'Is the wood painted or chemically coated?', options: { yes: 'Yes / unsure', no: 'Untreated wood' } },
};

const commonGuidance: Record<string, string> = {
  'Rác còn lại theo quy định địa phương': 'Residual waste according to local rules',
  'Thu gom tái chế nếu nơi tiếp nhận chấp nhận': 'Recycling collection if accepted locally',
  'Nguồn nguyên tắc chung; chưa xác minh tuyến thu gom tại địa phương:': 'General-principle references; local collection is not verified:',
};

export function englishItem(id: string): EnglishItem | undefined {
  return englishItems[id];
}

export function localizeItemName(id: string, value: string, language: Language): string {
  return language === 'en' ? englishItems[id]?.name ?? englishItemNames[id] ?? value : value;
}

export function localizeQuestion(id: string, value: string, language: Language): string {
  return language === 'en' ? questions[id]?.label ?? value : value;
}

export function localizeAnswer(questionId: string, optionId: string, value: string, language: Language): string {
  return language === 'en' ? questions[questionId]?.options[optionId] ?? value : value;
}

/** English counterpart of the server's safety override, chosen from the reported condition. */
export function safetyAdvice(answers: Record<string, string>): string {
  if (answers.contamination === 'hazardous') {
    return 'Do not rinse, empty, mix, reuse, compost, or put the item in ordinary recycling. Avoid contact and ask an authorized hazardous-waste service for instructions.';
  }
  if (answers.contamination === 'unknown') {
    return 'Keep the item separate if safe. Do not assume it is clean or suitable for reuse or recycling; identify the substance or ask an authorized local service before handling it.';
  }
  if (answers.battery_state === 'active_incident') {
    return 'Do not touch, move, charge, open, or handle a hot, smoking, or burning battery. Move people away and contact emergency responders for instructions.';
  }
  if (answers.battery_state === 'damaged' || answers.battery_state === 'unknown') {
    return 'Do not use, charge, dismantle, puncture, or handle the damaged battery directly. Ask an authorized local service how to isolate and transport it safely.';
  }
  if (answers.chemical_state === 'yes') {
    return 'Keep the container and label intact if safe. Avoid contact, pouring, mixing, or rinsing, and ask an authorized hazardous-waste service for instructions.';
  }
  if (answers.pressure === 'yes') {
    return 'Keep the container intact and away from heat. Do not puncture, crush, burn, or remove its valve; ask an authorized service how to hand it over.';
  }
  if (answers.hot === 'no') {
    return 'Do not touch or discard the cigarette while it may still be hot or burning. Keep a safe distance and follow local fire-safety guidance.';
  }
  if (answers.sharp === 'yes') {
    return 'Do not touch the sharp edge with bare hands. Use a tool to place the item in a puncture-resistant container, seal it, and label it to protect collection workers.';
  }
  if (answers.coating === 'yes') {
    return 'Do not burn or reuse the item while its coating is unidentified. Check the coating and ask an appropriate local service about handling it.';
  }
  if (answers.bulb_type === 'fluorescent' || answers.bulb_type === 'unknown') {
    return 'Keep the bulb intact if safe, avoid breaking it, and check the collection route for that bulb type. Do not put it with ordinary glass bottles.';
  }
  return 'Do not handle or place this item in ordinary recycling while the safety concern is unresolved. Keep it separate if safe and follow guidance from an authorized local service.';
}

function localizeDynamicAdvice(id: string, context: AdviceContext): string | undefined {
  const item = englishItems[id];
  if (!item) return undefined;
  const answers = context.answers ?? {};

  if (context.safetyOverride || answers.contamination === 'hazardous' || answers.contamination === 'unknown') {
    return safetyAdvice(answers);
  }

  return situationalAdvice(answers)?.join(' ');
}

/** Ordinary (non-safety) advice for the condition the user reported. */
export function situationalAdvice(answers: Record<string, string>): string[] | undefined {
  const guidance: string[] = [];
  if (answers.contamination === 'food') {
    guidance.push('Remove visible food residue if safe, let the item dry, and keep it separate from clean recyclables.');
  } else if (answers.contamination === 'clean') {
    guidance.push('Keep the item clean and dry before reuse or collection.');
  }
  if (answers.condition === 'usable') {
    guidance.push('Reuse it only if it is clean, intact, and safe for its intended use.');
  } else if (answers.condition === 'damaged') {
    guidance.push('Stop using it if damaged, and keep it separate while you check the appropriate collection route.');
  } else if (answers.condition === 'unknown') {
    guidance.push('Check its condition before reuse; if uncertain, keep it separate and verify local guidance.');
  }
  if (answers.contamination === 'food' || answers.condition) {
    guidance.push('Verify local acceptance before recycling or disposal.');
  }
  return guidance.length ? guidance : undefined;
}

function containsVietnameseText(value: string): boolean {
  return /[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]/i.test(value);
}

export function localizeKbText(
  id: string,
  value: string,
  kind: 'headline' | 'baseAdvice' | 'avoid' | 'caution' | 'why' | 'endOfUse' | 'step',
  index: number,
  language: Language,
  context: AdviceContext = {},
): string {
  if (language !== 'en') return value;
  const item = englishItems[id];
  if (!item) return commonGuidance[value] ?? value;
  if (kind === 'headline' && value.startsWith('Bạn đang xem hướng dẫn cho')) return item.headline;
  if (kind === 'baseAdvice' && index === 0 && value === item.baseAdviceSource) return item.baseAdvice;
  if (kind === 'baseAdvice') {
    const dynamicAdvice = localizeDynamicAdvice(id, context);
    if (dynamicAdvice) return dynamicAdvice;
    if (!containsVietnameseText(value)) return value;
    return `For a ${item.name.toLocaleLowerCase('en')}, check its condition and follow local collection guidance before reuse, recycling, or disposal.`;
  }
  if (kind === 'avoid' && index === 0) return item.avoid;
  if (kind === 'caution' && index === 0) return item.caution;
  if (kind === 'why') return item.why;
  if (kind === 'endOfUse') return item.endOfUse;
  if (kind === 'step') {
    if (context.safetyOverride) {
      return localizeDynamicAdvice(id, context) ?? 'Do not handle or place this item in ordinary recycling while the safety concern is unresolved. Keep it separate if safe and follow guidance from an authorized local service.';
    }
    return item.steps[index] ?? value;
  }
  return commonGuidance[value] ?? value;
}

export function localizeReason(id: string, value: string, language: Language, answers: Record<string, string> = {}): string {
  if (language !== 'en') return value;
  const item = englishItems[id];
  if (value.startsWith('Bạn đã chọn vật thể:')) {
    return `You selected ${item?.name.toLocaleLowerCase('en') ?? 'this item'}; the system does not infer a specific object from the YOLO label.`;
  }
  if (value.startsWith('Hướng xử lý tham khảo:')) {
    return 'Suggested handling follows the item-specific guidance above; local collection acceptance has not been verified.';
  }
  if (answers.contamination === 'food' || value.includes('Dư lượng thức ăn')) {
    return 'Food residue may affect whether the item is accepted; local recovery options have not been verified.';
  }
  if (answers.contamination === 'hazardous' || value.includes('hóa chất') || value.includes('chất nguy hiểm')) {
    return 'A possible hazardous substance was reported, so safety takes priority over material recovery.';
  }
  if (answers.contamination === 'unknown' || answers.condition === 'unknown') {
    return 'The item condition or residue is uncertain, so ordinary reuse or recovery cannot be confirmed.';
  }
  if (answers.condition === 'damaged' || value.includes('hư hại') || value.includes('hư hỏng')) {
    return 'The item may be damaged; check that it can be handled safely before reuse or collection.';
  }
  return 'This suggestion reflects the reported item and condition; confirm local collection requirements before handling it.';
}

export function localizeKnowledgeNotice(value: string, language: Language): string {
  if (language !== 'en') return value;
  return 'General reference only; local collection routes and acceptance have not been verified.';
}
