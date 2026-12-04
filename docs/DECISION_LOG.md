# Decision log

| # | Decision | Alternatives considered | Reason |
|---|---|---|---|
| D1 | Keep face recognition as the main idea, with an original angle: three-band decisions, stranger testing, embeddings-only storage, LBPH baseline | Switch to a Project Bank idea; proxy check-in anomaly detector | Nikola's own idea. The originality comes from how decisions and evaluation are designed, not from the task itself |
| D2 | Data from consenting friends and family, with pseudonymous IDs | Public datasets (LFW, AT&T) | Public dataset downloads were blocked in the build environment. Volunteers' phone photos are also closer to real check-in conditions |
| D3 | Pretrained dlib ResNet embedding, no training | Train a CNN; fine-tune FaceNet | About 10 people is far too few to train a network. Transfer learning of the representation is the appropriate method |
| D4 | Baseline = LBPH on the same detected and aligned crops | Haar cascade + LBPH; Eigenfaces | Sharing the detector and alignment isolates the recognition step, so the comparison is fair |
| D5 | Template = mean of a person's enrollment embeddings, cosine similarity | Nearest single photo (1-NN) | More stable with 5 photos, and one vector per person |
| D6 | Thresholds calibrated only on enrollment (session A) photos: accept = highest different-person score + 0.01, review = 95th percentile of different-person scores | Tuning on the test photos | Tuning on test data would leak and give optimistic results. A false accept costs more than a false reject, so the accept threshold targets zero false accepts on calibration data |
| D7 | Session B photos and strangers form the frozen test set, scored once | Random photo-level split | Photos of the same session are near-duplicates. A random split would leak (ML deck, slide 8) |
| D8 | Confidence intervals by bootstrapping over people, not photos | Bootstrap over photos | Photos of one person are not independent |
| D9 | Uncertain matches go to professor review, never auto-accepted | Single threshold | Selective prediction: the professor checks the rare uncertain cases in person |
| D10 | Store embeddings only. Review items hold candidate ID + score, no image | Store photos for the professor to look at | Data minimisation. The professor verifies the student in person in class |
| D11 | Manual check-in always available | Face-only | Camera failure, and students who do not consent to biometrics |
| D12 | Ask "Is this you?" before recording an accepted match | Record immediately | Catches honest misidentification. It does not stop an impostor who presses Yes |
| D13 | Saving confirmed check-in photos and learning from them is opt-in per person (changes D10 for those people) | Save for everyone; never save | Requested to improve recognition. Only matches that also fit the original enrollment are learned, newest 10 used, to limit drift. Effect on accuracy not yet evaluated |
| D14 | Names on screen come from a separate file outside the project | Store names in the database | The database stays pseudonymous |
| D15 | Admin (PROF) needs a password; only a salted hash is stored outside the project | Keep the open user picker | Sessions, reviews and class lists are professor actions. Students still have no password (prototype) |
| D16 | Head-turn liveness check with a random direction, selectable per session | Blink detection; no liveness | Uses the same 5-point landmarks. Rejects a rotated flat photo in principle; does not stop video replay, photo swapping or masks |
| D17 | Hands-free mode only detects a face before running the normal check-in, and waits for the frame to empty | Recognise continuously | Avoids repeated records and review items from one person |
| D18 | Students without face data can be added and marked present manually, with a reason | Face-only class list | Supports D11 for people who opt out |
| D19 | Adaptive templates (D13) are **experimental, not evaluated**, and off by default behind `FACECHECK_ADAPTIVE=1`. While off, learned face codes are ignored | Keep on for consenting people | Template poisoning: one false accept could add a stranger's face to a profile and make later false accepts more likely. The enrollment-anchor check limits drift, not this |
| D20 | The "Is this you? Yes/No" step (D12) is a convenience feature, **not a security control** | Present it as verification | An impostor can simply press Yes. It only catches honest misidentification |
| D21 | Every app page says when thresholds are not calibrated | Show thresholds silently | Default thresholds were not derived from data, so results are demo only |
