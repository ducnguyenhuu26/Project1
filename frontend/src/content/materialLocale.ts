import type { Language } from '../lib/language';
import type { Material } from '../types';

type MaterialCopy = Pick<Material, 'name' | 'examples' | 'description' | 'do' | 'avoid' | 'caution' | 'vn_tip'>;

const englishMaterials: Record<string, MaterialCopy> = {
  plastic: {
    name: 'Plastic',
    examples: ['plastic bottle', 'bottle cap', 'straw', 'plastic cup'],
    description: 'Plastic item; an image cannot identify its resin code or cleanliness.',
    do: ['Empty it, rinse if practical, and let it dry. Check whether this plastic is safe to reuse.', 'Separate the bottle and cap if your collector requires it.'],
    avoid: ['Do not burn plastic or mix it with organic waste.'],
    caution: 'Heavily soiled, multilayer, or chemical-contaminated packaging needs guidance from a qualified waste collector. Avoid handling hazardous chemical residue without proper protective equipment.',
    vn_tip: 'Ask your local collector which plastics they accept.',
  },
  paper: {
    name: 'Paper / cardboard',
    examples: ['cardboard box', 'scrap paper', 'paperboard'],
    description: 'Paper and cardboard; the model may confuse plastic-coated or multilayer packaging.',
    do: ['Keep paper dry, flatten it, and separate it from wet waste.'],
    avoid: ['Do not assume every paper cup or milk carton is recyclable as ordinary paper.'],
    caution: 'Greasy, coated, or multilayer paper products should be checked before sorting.',
    vn_tip: 'Collect clean paper separately and follow local collection rules.',
  },
  metal: {
    name: 'Metal',
    examples: ['drink can', 'metal lid', 'tin can'],
    description: 'An item that looks metallic; an image cannot confirm its composition or residue.',
    do: ['Empty ordinary cans and collect them separately if accepted locally.'],
    avoid: ['Do not puncture, crush, or burn aerosol cans or pressurized containers.'],
    caution: 'Sharp edges can cause cuts. Aerosol cans and chemical containers need separate handling.',
    vn_tip: 'Ask your collector about cans, scrap metal, and hazardous containers.',
  },
  cigarette_litter: {
    name: 'Cigarette butt',
    examples: ['cigarette filter', 'extinguished cigarette', 'cigarette stub'],
    description: 'The model only recognizes a cigarette-filter-like shape; it cannot tell whether it is still hot.',
    do: ['Pick it up only when fully extinguished and cool; use a suitable tool or gloves if needed.', 'Put it in residual waste according to local collection guidance.'],
    avoid: ['Do not touch a lit or hot cigarette butt.', 'Do not put it in drains, toilets, soil, or paper/plastic recycling.'],
    caution: 'A cigarette butt may retain heat and contain contaminants; an image cannot confirm it is safe.',
    vn_tip: 'If it may still be smoldering, keep your distance and follow local safety guidance.',
  },
  battery: {
    name: 'Battery',
    examples: ['household battery', 'rechargeable battery'],
    description: 'Manual lookup only; this type is not currently recognized by AI.',
    do: ['Keep the casing intact, cover loose battery terminals if needed, and take it to an appropriate collection point.'],
    avoid: ['Do not burn, dismantle, or put it in household waste.'],
    caution: 'Avoid direct contact with damaged, swollen, or leaking batteries.',
    vn_tip: 'Find a locally announced battery take-back point.',
  },
  glass: {
    name: 'Glass',
    examples: ['glass bottle', 'broken glass'],
    description: 'Manual lookup only; this type is not currently recognized by AI.',
    do: ['Wrap and label broken or sharp glass before handing it over.'],
    avoid: ['Do not leave broken glass loose in an unmarked waste bag.'],
    caution: 'Broken glass can injure collection workers.',
    vn_tip: 'Check whether your local collector accepts glass.',
  },
  organic: {
    name: 'Organic waste',
    examples: ['leftover food', 'fruit peel'],
    description: 'Manual lookup only; this type is not currently recognized by AI.',
    do: ['Separate it when your area has an appropriate collection route.'],
    avoid: ['Do not mix it with sharp objects or chemicals.'],
    caution: 'Keep it sealed to reduce odors and pests.',
    vn_tip: 'Follow local collection schedules and sorting rules.',
  },
  textile: {
    name: 'Textiles / clothing',
    examples: ['old jacket', 'used clothing', 'fabric scraps', 'fabric bedding'],
    description: 'Fabric items and some woven-surface goods; an image cannot confirm hygiene or reusability.',
    do: ['If clean and usable, consider washing, repairing, or donating through a verified program.', 'Keep soiled or torn fabric separate and ask your local collector how to handle it.'],
    avoid: ['Do not wear or donate items suspected of chemical, mold, or bodily-fluid contamination.'],
    caution: 'The textile label may include stuffed toys or fabric-containing items; the model cannot confirm their exact composition or cleanliness.',
    vn_tip: 'Textile collection options vary by area; confirm before dropping items off.',
  },
  rubber: {
    name: 'Rubber',
    examples: ['tire', 'rubber sole'],
    description: 'An image alone cannot establish composition or recyclability.',
    do: ['Keep it separate and ask your collector about suitable collection routes.'],
    avoid: ['Do not burn rubber.'],
    caution: 'Bulky tires may require a specialist service.',
    vn_tip: 'Do not assume local collection accepts every type of rubber.',
  },
  e_waste: {
    name: 'Electronic waste',
    examples: ['broken phone', 'damaged charger', 'electronic device', 'speaker', 'headphones', 'old radio', 'computer memory'],
    description: 'Devices may contain batteries and hazardous components; an image cannot reveal their internal condition.',
    do: ['Keep the device intact and use an officially announced take-back program or authorized provider.'],
    avoid: ['Do not dismantle, crush, burn, or put it in household waste.'],
    caution: 'Avoid contact with swollen or leaking batteries or hot devices; follow qualified guidance.',
    vn_tip: 'Check for an official local take-back program; this app does not provide unverified locations.',
  },
  composite_packaging: {
    name: 'Multilayer / composite packaging',
    examples: ['milk carton', 'plastic-coated carton', 'multilayer packaging'],
    description: 'An image cannot determine the layers or composition of packaging.',
    do: ['Empty it if safe and check your collector’s instructions.'],
    avoid: ['Do not assume multilayer packaging can go with ordinary paper recycling.'],
    caution: 'Acceptance depends on packaging composition and local infrastructure.',
    vn_tip: 'If acceptance guidance is unclear, follow local residual-waste rules.',
  },
  sanitary_waste: {
    name: 'Sanitary waste',
    examples: ['used face mask', 'diaper'],
    description: 'Manual lookup only; used items may require separate hygienic handling.',
    do: ['Seal it to limit contact and dispose of it through the local residual-waste stream.'],
    avoid: ['Do not put it in recycling or organic waste.'],
    caution: 'If unusual chemical or biological contamination is suspected, follow health-authority guidance.',
    vn_tip: 'Follow local collection requirements.',
  },
  ceramic: {
    name: 'Ceramics',
    examples: ['broken bowl', 'ceramic tile'],
    description: 'Ceramics are not the same as recyclable glass.',
    do: ['Wrap broken pieces securely and label them to protect collection workers.'],
    avoid: ['Do not put them in glass-bottle collection bins.'],
    caution: 'Broken pieces can cause cuts.',
    vn_tip: 'Ask locally about bulky or residual-waste rules.',
  },
  wood: {
    name: 'Wood',
    examples: ['wood offcut', 'wooden chopsticks'],
    description: 'Do not sort wood as paper; painted or coated wood may need separate handling.',
    do: ['Reuse it if safe; ask your collector about bulky items.'],
    avoid: ['Do not burn painted wood or wood with unknown chemical coatings.'],
    caution: 'An image cannot identify coatings or preservatives.',
    vn_tip: 'Follow local guidance for bulky wood collection.',
  },
  sharps: {
    name: 'Sharp objects',
    examples: ['needle', 'razor blade', 'sharp glass fragment'],
    description: 'Do not touch with bare hands; potentially medical sharps need professional guidance.',
    do: ['For ordinary broken items, use a tool and a puncture-resistant container, then label it clearly.'],
    avoid: ['Do not put loose sharps in soft bags or press waste down by hand.'],
    caution: 'Needles or potentially contaminated objects must be handled under health-provider or local-authority guidance.',
    vn_tip: 'There is no single collection route that applies everywhere.',
  },
  chemical_container: {
    name: 'Chemical container',
    examples: ['chemical bottle', 'pesticide container', 'aerosol can'],
    description: 'An image cannot identify the contents or toxicity of any residue.',
    do: ['Keep it closed if safe and use a verified hazardous-waste collection point or provider.'],
    avoid: ['Do not pour residues down drains, mix chemicals, puncture, or burn the container.'],
    caution: 'Avoid contact and follow the product label or qualified guidance.',
    vn_tip: 'Do not rinse chemical packaging yourself; check official local guidance.',
  },
};

const classNames: Record<string, string> = {
  plastic: 'Plastic', paper: 'Paper / cardboard', metal: 'Metal', glass: 'Glass',
  cigarette_litter: 'Cigarette butt', battery: 'Battery', organic: 'Organic waste',
  textile: 'Textiles / clothing', rubber: 'Rubber', e_waste: 'Electronic waste',
  composite_packaging: 'Multilayer / composite packaging', sanitary_waste: 'Sanitary waste',
  ceramic: 'Ceramics', wood: 'Wood', sharps: 'Sharp objects', chemical_container: 'Chemical container',
};

const englishStreams: Record<string, string> = {
  hazardous: 'Hazardous waste · separate collection',
  medical: 'Medical waste',
  sharps: 'Sharps · seal securely',
  ewaste: 'Electronic waste collection',
  special_collection: 'Separate collection · check acceptance',
  organic: 'Organic waste / compost',
  recyclable: 'Recycling / scrap collection',
  reuse: 'Prioritize reuse / donation',
  residual: 'Residual household waste',
};

export function materialName(id: string, language: Language, fallback = id): string {
  return language === 'en' ? classNames[id] ?? fallback : fallback;
}

export function streamName(id: string, language: Language, fallback = id): string {
  return language === 'en' ? englishStreams[id] ?? 'Check local collection guidance' : fallback;
}

export function localizeMaterial(material: Material, language: Language): MaterialCopy {
  return language === 'en' ? englishMaterials[material.id] ?? {
    name: material.name,
    examples: material.examples,
    description: material.description,
    do: material.do,
    avoid: material.avoid,
    caution: material.caution,
    vn_tip: material.vn_tip,
  } : material;
}

export function englishMaterial(id: string): MaterialCopy | undefined {
  return englishMaterials[id];
}
