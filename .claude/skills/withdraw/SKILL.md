---
name: withdraw
description: Right to withdraw - permanently remove a person's face codes, attendance and saved check-in photos from FaceCheck. Only when the user types /withdraw with a person code.
disable-model-invocation: true
---

# Withdraw a person

This cannot be undone.

1. The argument is the person code (e.g. P02). If it is missing or not like P01-P99 / S01-S99, ask.
2. Say what will be deleted (face codes, attendance, saved check-in photos for that code) and ask
   for a final yes naming the code.
3. Stop the app if you started it, then run from the project root:
   `.venv\Scripts\python.exe scripts\withdraw.py <ID>`
4. Report the script's output. Tell the user what they must still do by hand: delete this
   person's folders in FaceCheck_data and their entries in the names and photo-consent
   JSON files on the Desktop. Do not delete those yourself, and do not open them.
5. Restart the app (run-app skill).
