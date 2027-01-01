const frozen = [
  [
    "Secret Wars leads the 2027 slate. It’s the only film with a scenario above a billion dollars.",
    "The Hunt for Gollum opens on the same day. These runs don’t model competition for screens. The most recent eligible gross comes from Endgame in 2019.",
  ],
  [
    "Both earlier films cleared a billion dollars. Even the strongest of these six scenarios falls short.",
    "Only two earlier films inform the franchise history. Neither cost nor the choice of creative team tells us whether families will return for repeat screenings.",
  ],
  [
    "A long return to the screen. Starfighter could take third place under a different set of assumptions.",
    "The last linked film opened in 2010. The effects of a generation of new viewers are hard to capture in a cost scenario.",
  ],
  [
    "A side story with room to move. Its highest scenario clears the central estimate for Shrek 5.",
    "Nine eligible grosses span several eras. A spin-off may inherit less of the main series’ audience, and Solo has no eligible gross here.",
  ],
  [
    "The earliest film in the slate, with more than $200M separating its outer scenarios.",
    "A long gap and a studio transition complicate comparisons with the five earlier films.",
  ],
  [
    "A December release sharing opening day with Secret Wars. The six earlier films set a formidable benchmark.",
    "The historical set combines the two Jackson trilogies. This side story may draw a different audience. The opening-day clash isn’t modeled.",
  ],
  [
    "The animated trilogy supplies a starting point for the live-action sequel.",
    "The live-action predecessor falls outside the history window. There’s no adjustment for the change in format.",
  ],
  [
    "Two early installments set the reference point. More recent results sit outside the historical window.",
    "The second film cleared $400M worldwide. These inputs can’t tell us whether the audience has grown again since 2023.",
  ],
  [
    "Just one eligible worldwide gross supports these scenarios. Read this estimate especially cautiously.",
    "Across the Spider-Verse contributes cost context but lacks a qualifying worldwide gross in this snapshot. Only one collaborator profile is available.",
  ],
  [
    "The newest films in this series are outside the historical window, leaving three eligible grosses.",
    "Four linked titles provide context. King of the Monsters lacks a qualifying worldwide total and later releases are outside the cutoff.",
  ],
];

const early: Record<number, string> = {
  0: "Secret Wars leads the 2027 slate. It’s the only film with a central estimate above a billion dollars.",
  1: "Both earlier films cleared a billion dollars worldwide. Even the highest budget scenario falls short.",
  2: "Seventeen years after Shrek Forever After, the fifth film sits below the last three entries in every budget scenario.",
  3: "Starfighter edges Frozen 3 by less than $10M. The two films’ budget scenarios overlap.",
  4: "The first opening on the slate. Its central estimate comes within $2M of the original film’s worldwide gross.",
  8: "The estimate sits just above Into the Spider-Verse and well below the reported gross for its sequel.",
};
const franchise = [
  "Secret Wars leads the slate. Its estimate sits between Infinity War and Endgame. Doomsday has no eligible gross in this snapshot.",
  "Both previous films passed a billion dollars worldwide. The third film’s central estimate falls between the two.",
  "After seventeen years away, Shrek returns with a central estimate above the last installment and below Shrek 2.",
  "Starfighter draws on the wider Star Wars series. A new story and cast make that comparison less certain.",
  "The first opening of the year. Its estimate is above Collision Course and below the series’ two biggest films.",
  "Gollum shares its US opening with Secret Wars. The estimate draws on both earlier Middle-earth trilogies.",
  "The animated trilogy provides the comparison for this live-action sequel. The change in format makes it a less direct match.",
  "The first two films anchor this estimate. More recent installments fall outside the research window.",
  "The central estimate sits between the first two animated films. The second film’s reported worldwide total anchors the comparison.",
  "The estimate is above Godzilla vs. Kong. Later releases fall outside the research window.",
];
export function introduction(id: number, source: import("@/lib/slate").Source) {
  if (source === "retention") return franchise[id];
  const isEarly = source === "early";
  return isEarly ? (early[id] ?? frozen[id][0]) : frozen[id][0];
}
export function limitation(id: number, isEarly: boolean) {
  if (id === 8 && isEarly)
    return "Only two earlier films inform this comparison. The team stays fixed across all three runs, so changing the budget can’t capture shifts in audience demand.";
  return frozen[id][1];
}
