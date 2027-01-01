# Targets

**The goal:** good-looking 3D models, 70 to 90 % true to the real item, built on a PC with **no graphics card and 2 to 4 GB of memory**.
Every change is judged on that PC, never on a fast one. A graphics card may only make the same result come sooner.

| # | Target | Passed when | Measured with |
|---|---|---|---|
| 1 | One engine | the same photos give the same shape with and without a graphics card, and however much memory is free | `score_scans.py --cores 2` and without |
| 2 | True shape | 90 % of the surface within 2 % of the item's size on items of known shape; never under 70 % | `benchmarks/truth.py` |
| 3 | Steady size | Draft, Normal and High of one scan agree within 3 % | `score_scans.py --quality` |
| 4 | Small memory | a 4 GB PC: at most 1.2 GB; a 2 GB PC: at most 0.7 GB (Draft) | `score_scans.py --cores 2` (peak_gb) |
| 5 | Bearable time | Normal in 5 minutes or less on 2 cores of the test PC, 40 photos | the same |
| 6 | Good looks | sharp, even texture; judged by eye on all test scans, none worse than before | renders next to a photo |
| 7 | Honest | a wrong model is never called good or usable | the verdict on models known to be wrong |

Work on the first target that is not passed. No rule for one scan: a fix must help the whole test set.

**Items:** solid, plain and glossy ones. See-through items (glass, clear plastic) are not a target since 2026-12-29.
**First of all: filled dishes** (bowls, plates and trays with food, since 2026-12-30): smooth outsides, no holes, no lumps. Empty dishes are rare.
Judge a change on `curry`, `dinner`, `thali` and `plate` of `benchmarks/truth.py` before the others.

## Results

Measured 2026-12-31 on 2 threads (one core) of an i5-11400H, no graphics card, a second build running next to it. "True": share of the surface within 2 % of
the item's size, model against item and item against model together (in brackets: within 1 %). Known items are drawn by computer, so their true shape is known.

| Known dish, 40 photos | True | Holes | Time | Memory |
|---|---|---|---|---|
| curry (full bowl) | 99.6 % (95.9) | 0 | 234 s | 1.00 GB |
| dinner (full plate) | 93.6 % (74.6) | 0 | 225 s | 0.98 GB |
| plate | 96.2 % (84.1) | 0 | 236 s | 0.96 GB |
| white (empty, plain, glossy bowl) | 97.4 % (87.5) | 0 | 225 s | 1.05 GB |
| thali (steel tray, bowls, cups) | 91.9 % (77.9) | 1, between two touching cups | 200 s | 0.89 GB |
| curry, Draft | 99.6 % (94.2) | 0 | 161 s | 0.83 GB |
| thali, Draft | 84.7 % (59.0) | 0 | 151 s | 0.83 GB |
| dinner, High | 94.2 % (76.4) | 0 | 290 s | 1.42 GB |
| a real box, 78 photos | not known | - | 322 s | 1.07 GB |
| curry, two real cores (as the app builds without the card) | 99.6 % (95.9) | 0 | 155 s | 1.01 GB |
| curry, box "Use graphics card" ticked (RTX 3050, 12 threads) | 99.7 % (95.7) | 0 | 100 s | 2.20 GB |

The same five dishes on Linux (Ubuntu 24.04 in WSL, two cores, 3.7 GB): curry 98.1 %, dinner 93.7 %, plate 96.3 %, white 97.4 %, thali 93.6 % true (1 hole, as on Windows); 153 to 189 s, 1.06 to 1.17 GB. The curry bowl is as true as on Windows: `truth.py` had lined this almost round item up half a turn wrong; the right way round both reach 99.8 %.

| # | Target | Now |
|---|---|---|
| 1 | One engine | met: curry 99.7 % and 154.9 mm wide with all AI models on the graphics card, 99.6 % and 155.6 mm without it |
| 2 | True shape | met on the five dishes in Normal (92 to 99.6 %) |
| 3 | Steady size | met where measured: curry 155.0 / 155.6 mm wide in Draft / Normal |
| 4 | Small memory | 4 GB PC: met (1.05 GB). **2 GB PC: not met**, Draft takes 0.83 GB instead of 0.7 (the cut-out AI) |
| 5 | Bearable time | met: under 4 minutes with 40 photos, 5.4 with 78 |
| 6 | Good looks | real filled dishes by eye: 4 of 5 good, 1 accepted (its thin steel rim is partly missing, filmed from above only) |
| 7 | Honest | a scan with a side missing is called "failed", also when it looks fine |

## Mistakes and their status

A mistake goes on this list when it is found, not when it is fixed. "Checked with" names what fails if it comes back.

| Mistake | Cause | Status | Checked with |
|---|---|---|---|
| A bowl came out as a closed lump | depths guessed by AI and smoothed | fixed 12-28: distances are measured between photos | `truth.py` bowl |
| Small holes right through thin walls | inside and outside are guessed from different photos and miss each other | fixed 12-30: closed by a thin skin (`stereo._skins`); wide openings and those the photos look through stay | `test_stereo.py` (3 tests) |
| A wide hole in a well measured wall, only in the build without the graphics card | inside and outside cancelled each other out; stray solid cells and the far side behind it passed for the wall. With the card it was just narrow enough to be closed | fixed 2027-01-01: where photos measured a surface there is one (`stereo._close`) | `test_a_weak_spot_in_a_measured_wall_is_closed_though_the_far_side_is_behind_it` |
| The first version of that closed nothing in walls thinner than 4 grid cells | the test ball reached through the hole from both sides | fixed 12-30, found in a full build of the curry bowl | `test_a_small_hole_with_thin_edges_is_closed` |
| Holes through the bottom, thin floors torn | smoothing against nothing below the table | fixed 12-30: smoothed first, cut at the table after | `test_a_thin_floor_stays_closed` |
| Lumps and waves on plain parts | guesses of many photos, each a little off | fixed 12-30: only what is guessed is evened out (`stereo.even_out`) | `test_lumps_are_taken_out_of_what_is_only_guessed` |
| Plate's well bulged upwards, plain round items dented | the AI form leans; borrowed distances left ripples | fixed 12-30 | `truth.py` plate, plain |
| Lump in a hollow that only 2 photos look into | those photos had no say against the rest | fixed 12-30 | `truth.py` white |
| Item ended above the table | a dark foot was not measured | fixed 12-30: the grid always starts at the table | `truth.py` |
| Outlines: base or rim cut off, shadow, cloth or knee taken along, brown food taken for a hole, leaves lost | the wrong one of the AI's answers was taken; search box too loose; flash shadows | fixed 12-30: the answer the other photos agree with, an exact box, four points on the item, evened light | `test_cutout.py` |
| A photo with a wrong camera position spoilt the outlines | it was counted like the others | fixed 12-30 | `test_cutout.py` |
| 290 s and 250 MB of AI files | full-size models | fixed 12-30: 8-bit models (94 MB), faster search | `truth.py --cores 2` |
| Table colour on the foot of plain bowls | the model is a hair larger than the item there | fixed 12-30: colour only from inside the item's outline | `test_colour_comes_from_the_item_only` |
| One drawn box was lost on the way round when photos are far apart | an outline that was only expected was passed on like one that was found | fixed 12-30: only found ones are passed on, and a deep bowl's turns with the camera | `test_one_drawn_box_is_followed_round` |
| **The app did not know where a plain table is** (4 of 5 real dishes). From this one cause: shadow and cloth taken for the item, plates too low, bowls without their foot, a hole in a plate, cloth colour on the foot | a table was only found by sharp points on it | fixed 12-30: `ground.py` lays the photos onto a guessed plane until they agree; also stains, folds and shadows count. 25 scans: 22 found (known items exactly, real ones within 0.5 % of the width), 3 "none", 0 wrong | `test_ground.py` |
| ... on a cloth with folds it finds none, and the foot is estimated as before | a folded cloth is no plane | open: a flat table or cloth helps | real salad in a white bowl |
| A bowl with a belly stood on a solid block as wide as itself | photos that can't see a spot, because the item is in the way, were counted as if they saw something solid there | fixed 12-30: only the photos that can see a spot decide (`core/shape.cpp`, `sees`) | `test_the_space_under_a_belly_stays_empty` |
| The same bowl from the other side, and a round dent in the salad bowl's wall | low photos show on one side only how a bowl narrows; on the other sides no photo can tell, and the widest shape that is possible stayed | fixed 12-30: an item that is round from above is round below its rim too (`stereo._rings`): what one side shows to be air is air on the unseen side of the ring | `test_a_round_bowl_narrows_on_the_side_without_low_photos_too` |
| Potatoes in a steel bowl: the bowl was lost, only the potatoes were built | each photo was asked with the bounds of the last outline; an answer never reaches out of its box, so what was lost once never came back | fixed 12-30: 3 % room around it, as a drawn box has | `test_what_one_photo_loses_the_next_one_finds_again` |
| Hidden sides were a patchwork of hard colour patches | a spot no photo sees took the colour of the nearest seen one | fixed 12-30: a smooth passage between the colours around it | `test_a_hidden_side_has_no_hard_patches` |
| Nobody was told that photos from low down are missing (imported videos: 3 of 5 dishes had none or few) | only gaps from side to side were looked for | fixed 12-30: the verdict says so | `test_missing_low_photos_are_told` |
| Without a recognised table (4 of 5 real dishes) plates ended up to 20 % of their height too low, bowls with a dark foot too high, or the build stopped with an error | the plate's rim was taken for its foot; the bowl's width above the foot for that of the foot | fixed 12-30: `stereo.bottom` | `test_where_an_item_without_a_table_ends` |
| Real salad: the salad itself was taken for the table, and the plate under it was cut off | a flat layer of food was as good a plane as a plain table without points | fixed 12-30: a plane with that much below it is no table | `test_a_flat_salad_on_a_plain_table_is_not_the_table` |
| Real salad: a hole through the steel plate, 6 % of its width | without a table the model is cut flat at its foot, and the thin plate's inside hung below the cut | fixed 12-30: `stereo.shut_foot`; a ring stays open | `test_a_thin_plate_has_no_hole_where_it_is_cut_flat` |
| Real salad on a sheet of blue paper: the paper was built as a rim of the plate, and its blue painted on the plate's outside | the cut-out AI takes both for one thing, and nobody asked the measured heights | fixed 12-31: `stereo.lay_aside`: what lies flat on the table goes, by its measured height, then as far as its colour goes. The known dishes lose nothing | `test_paper_under_a_plate_is_not_the_plate`, `test_an_item_on_a_bare_table_keeps_its_outline` |
| ... the first version of that cut 5 holes into the 2 mm floor of the white bowl | the floor is as flat on the table as paper is; "it sticks out from under the item" was asked when looking, not when taking away | fixed 12-31, found in a timed build; it had been checked on four dishes, not on this one | `test_a_thin_floor_on_a_napkin_stays`, `truth.py` white (holes 0) |
| ... a bowl's dark foot is still cut 5 to 15 % of its height too high there | from steeply above, the belly hides the foot | open: photos from low down help | `truth.py` curry |
| Loose strips and black gaps in food | a rule for clear bottles threw away good measurements of every real dish | fixed 12-30: rule removed (see-through items are no target) | by eye, real dishes |
| Small PCs built Draft on one core that rested half of the time | defaults from before the new engine | fixed 12-30 | `test_a_small_pc_is_not_held_back` |
| An empty mug's inside too shallow, handle ragged | plain, dark, few photos look in | open (empty items are rare) | `truth.py` mug |
| Two touching cups on a tray: a tunnel between them | no photo looks in there | open | `truth.py` thali |
| Real filled dishes were only tested from other people's videos (5 of uCO3D) | nobody scanned one with the app yet | open: needs a phone scan of a filled bowl and a filled plate | by eye |
| Real bag, photos from one side only: the walls of the room were a part of the model | no photo told where the bag ends, and the shape the outlines agreed on grew with every round (2.6 times; dishes 0.99 to 1.00) | fixed 12-31: grown past 1.8 times the first outlines, the first ones stay. The bag itself still needs photos from all round | `test_photos_that_agree_on_the_room_keep_their_first_outlines` |
| Real mouse: cloth between the loops of its cable is built as a part of it, the loops are lost | the cut-out AI takes loops and cloth for one thing; `stereo.lay_aside` only takes away what touches the outside | open (thin cables, not a dish) | by eye |
| A PC with graphics built in used them for the AI model: 2.1 GB of memory instead of 1.1, for 4 of 132 seconds | the card's driver keeps its own copy of everything | fixed 12-31: the card is used only when the user ticks the box; it is off by default, and the memory check asks for 1 GB more | `test_a_build_without_the_graphics_card_takes_two_cores` |
| "Use graphics card" ticked, but the laptop's own card did nothing | Windows lists the weak graphics inside the processor first, and only the depth model was sent there | fixed 12-31: the fast card is asked for, for all AI models (`cutout.Net`) | `test_a_graphics_card_that_fails_hands_over_to_the_processor`; build log ("runs on the graphics card") |
| A build meant for two cores used nearly four for some seconds | the texture library (xatlas) starts a thread for every core it sees | fixed 12-31: the build is tied to two cores (`power.setup`) | measured: 2.05 at most |
| Real white tub: a crease on its plain outside, on the side in shadow | hardly anything can be measured there, and the edge of a shadow is taken for a mark on the tub | open: even light helps | by eye |
