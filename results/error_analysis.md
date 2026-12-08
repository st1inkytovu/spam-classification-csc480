# Error analysis (100% training data, training seed 0, perturbed copy seed 1001)

Counts (test set: 131 spam, 903 ham):

| model      | perturbation   |   spam_evaded_baseline |   of_which_caught_by_char_aug |   spam_evaded_char_aug |   ham_newly_flagged_baseline |   ham_newly_flagged_char_aug |
|:-----------|:---------------|-----------------------:|------------------------------:|-----------------------:|-----------------------------:|-----------------------------:|
| logreg     | sub            |                      5 |                             2 |                      4 |                            2 |                            5 |
| logreg     | space          |                      5 |                             4 |                      2 |                            4 |                            1 |
| logreg     | typo           |                      5 |                             4 |                      2 |                            4 |                            7 |
| svm        | sub            |                      6 |                             2 |                      5 |                            4 |                            3 |
| svm        | space          |                      6 |                             2 |                      4 |                            2 |                            0 |
| svm        | typo           |                      4 |                             2 |                      2 |                            3 |                            4 |
| charlr     | sub            |                      3 |                             1 |                      3 |                            0 |                            0 |
| charlr     | space          |                      2 |                             0 |                      2 |                            1 |                            0 |
| charlr     | typo           |                      4 |                             1 |                      4 |                            0 |                            1 |
| distilbert | sub            |                      0 |                             0 |                      0 |                           46 |                            5 |
| distilbert | space          |                      5 |                             4 |                      2 |                            0 |                            0 |
| distilbert | typo           |                      7 |                             5 |                      2 |                            1 |                            1 |


## LR-word, `sub`: spam caught clean but missed perturbed (baseline)

- clean: 100 dating service cal;l 09064012103 box334sk38ch
  - perturbed: 100 dat!ng service cal;l 09064012103 box334sk38ch
  - caught by char-aug model
- clean: Dear Voucher Holder 2 claim your 1st class airport lounge passes when using Your holiday voucher call 08704439680. When booking quote 1st class x 2
  - perturbed: Dear Voucher Holder 2 c|aim your 1st class 4irp0rt lounge pa$ses when using Your ho|1day v0uch3r call 08704439680. Wh3n booking quote 1st class x 2
  - also missed by char-aug model
- clean: Romantic Paris. 2 nights, 2 flights from £79 Book now 4 next year. Call 08704439680Ts&Cs apply.
  - perturbed: Romantic Paris. 2 nights, 2 flights fr0m £79 Bo0k now 4 next year. Ca1l 08704439680Ts&Cs apply.
  - caught by char-aug model
- clean: Hi if ur lookin 4 saucy daytime fun wiv busty married woman Am free all next week Chat now 2 sort time 09099726429 JANINExx Calls£1/minMobsmoreLKPOBOX
  - perturbed: Hi if ur lookin 4 saucy daytime fun wiv bus+y marr!3d woman Am fr3e all next week Chat n0w 2 s0rt time 09099726429 JANINExx Calls£1/minMobsmore1KPOB0X
  - also missed by char-aug model

## LR-word, `space`: spam caught clean but missed perturbed (baseline)

- clean: 100 dating service cal;l 09064012103 box334sk38ch
  - perturbed: 100 da ting service cal;l 09064012103 box334sk38ch
  - caught by char-aug model
- clean: Dear Voucher Holder 2 claim your 1st class airport lounge passes when using Your holiday voucher call 08704439680. When booking quote 1st class x 2
  - perturbed: Dear Voucher H older 2 claim your 1st cla ss airport lounge passes when usin g Your holid ay vouche r ca ll 08704439680. When booking quote 1st class 
  - caught by char-aug model
- clean: Hi if ur lookin 4 saucy daytime fun wiv busty married woman Am free all next week Chat now 2 sort time 09099726429 JANINExx Calls£1/minMobsmoreLKPOBOX
  - perturbed: Hi if ur looki n 4 sau cy daytime fun wiv b usty married woman Am f ree a ll next week Chat no w 2 sort time 09099726429 JANINExx Calls£1/minMobsmoreL
  - also missed by char-aug model
- clean: Congrats! 1 year special cinema pass for 2 is yours. call 09061209465 now! C Suprman V, Matrix3, StarWars3, etc all 4 FREE! bx420-ip4-5we. 150pm. Dont
  - perturbed: C ongrats! 1 ye ar special cinema pass for 2 is yours. cal l 09061209465 no w! C Suprman V, Matrix3, StarWars3, etc all 4 FRE E! bx420-ip4-5we. 150pm.
  - caught by char-aug model

## SVM-word, `sub`: spam caught clean but missed perturbed (baseline)

- clean: RECPT 1/3. You have ordered a Ringtone. Your order is being processed...
  - perturbed: R3CPT 1/3. You have ordered a Ringt0n3. Your 0rder is being processed...
  - also missed by char-aug model
- clean: 100 dating service cal;l 09064012103 box334sk38ch
  - perturbed: 100 dat!ng service cal;l 09064012103 box334sk38ch
  - caught by char-aug model
- clean: Dear Voucher Holder 2 claim your 1st class airport lounge passes when using Your holiday voucher call 08704439680. When booking quote 1st class x 2
  - perturbed: Dear Voucher Holder 2 c|aim your 1st class 4irp0rt lounge pa$ses when using Your ho|1day v0uch3r call 08704439680. Wh3n booking quote 1st class x 2
  - also missed by char-aug model
- clean: Romantic Paris. 2 nights, 2 flights from £79 Book now 4 next year. Call 08704439680Ts&Cs apply.
  - perturbed: Romantic Paris. 2 nights, 2 flights fr0m £79 Bo0k now 4 next year. Ca1l 08704439680Ts&Cs apply.
  - caught by char-aug model

## SVM-word, `space`: spam caught clean but missed perturbed (baseline)

- clean: RECPT 1/3. You have ordered a Ringtone. Your order is being processed...
  - perturbed: R ECPT 1/3. You have ordered a Ringto ne. Your order is being proces sed...
  - also missed by char-aug model
- clean: 100 dating service cal;l 09064012103 box334sk38ch
  - perturbed: 100 da ting service cal;l 09064012103 box334sk38ch
  - caught by char-aug model
- clean: Dear Voucher Holder 2 claim your 1st class airport lounge passes when using Your holiday voucher call 08704439680. When booking quote 1st class x 2
  - perturbed: Dear Voucher H older 2 claim your 1st cla ss airport lounge passes when usin g Your holid ay vouche r ca ll 08704439680. When booking quote 1st class 
  - caught by char-aug model
- clean: Hi if ur lookin 4 saucy daytime fun wiv busty married woman Am free all next week Chat now 2 sort time 09099726429 JANINExx Calls£1/minMobsmoreLKPOBOX
  - perturbed: Hi if ur looki n 4 sau cy daytime fun wiv b usty married woman Am f ree a ll next week Chat no w 2 sort time 09099726429 JANINExx Calls£1/minMobsmoreL
  - also missed by char-aug model

## LR-char, `sub`: spam caught clean but missed perturbed (baseline)

- clean: Check Out Choose Your Babe Videos @ sms.shsex.netUN fgkslpoPW fgkslpo
  - perturbed: Check Out Choose Y0ur Babe Videos @ sm$.sh5ex.netUN fgkslpoPW fgkslpo
  - caught by char-aug model
- clean: RECPT 1/3. You have ordered a Ringtone. Your order is being processed...
  - perturbed: R3CPT 1/3. You have ordered a Ringt0n3. Your 0rder is being processed...
  - also missed by char-aug model
- clean: ringtoneking 84484
  - perturbed: rin9t0neking 84484
  - also missed by char-aug model

## LR-char, `space`: spam caught clean but missed perturbed (baseline)

- clean: Babe: U want me dont u baby! Im nasty and have a thing 4 filthyguys. Fancy a rude time with a sexy bitch. How about we go slo n hard! Txt XXX SLO(4msg
  - perturbed: Babe: U want me dont u baby! Im nasty an d have a thi ng 4 filthyguys. Fancy a rude ti me with a s exy bitch. How about we go s lo n ha rd! Txt XX X S
  - also missed by char-aug model
- clean: ringtoneking 84484
  - perturbed: rin gtoneking 84484
  - also missed by char-aug model

## DistilBERT, `sub`: spam caught clean but missed perturbed (baseline)


## DistilBERT, `space`: spam caught clean but missed perturbed (baseline)

- clean: New Tones This week include: 1)McFly-All Ab.., 2) Sara Jorge-Shock.. 3) Will Smith-Switch.. To order follow instructions on next message
  - perturbed: New Tones Th is we ek include: 1)McF ly-All Ab.., 2) Sara Jorge-Shoc k.. 3) Will Smith-Switch.. To order follow instructions on next messag e
  - also missed by char-aug model
- clean: Win the newest “Harry Potter and the Order of the Phoenix (Book 5) reply HARRY, answer 5 questions - chance to be the first among readers!
  - perturbed: Win the newest “Harry Potter a nd th e Order of t he Pho enix (Book 5) reply HARRY, answer 5 questions - chance to be the firs t among read ers!
  - caught by char-aug model
- clean: Thanks for the Vote. Now sing along with the stars with Karaoke on your mobile. For a FREE link just reply with SING now.
  - perturbed: Thanks for the Vote. Now sing along with th e s tars w ith Kar aoke on your mobil e. For a FREE link just reply wi th SING no w.
  - caught by char-aug model
- clean: Sexy Singles are waiting for you! Text your AGE followed by your GENDER as wither M or F E.G.23F. For gay men text your AGE followed by a G. e.g.23G.
  - perturbed: Sexy Sing les a re waiting for yo u! Text your AGE fol lowed by you r GENDER as wither M or F E.G.23F. For gay men te xt your AGE followed by a G. e.g
  - caught by char-aug model

## Clean-test spam missed by every baseline model

- Hello. We need some posh birds and chaps to user trial prods for champneys. Can i put you down? I need your address and dob asap. Ta r
- Latest News! Police station toilet stolen, cops have nothing to go on!
- In The Simpsons Movie released in July 2007 name the band that died at the start of the film? A-Green Day, B-Blue Day, C-Red Day. (Send A, B or C)
- Money i have won wining number 946 wot do i do next

## Clean-test ham flagged as spam by at least two baseline models

- (3 models) I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to  &lt;#&gt;
- (3 models) Hi! You just spoke to MANEESHA V. We'd like to know if you were satisfied with the experience. Reply Toll Free with Yes or No.
- (2 models) Dont you have message offer
- (2 models) Glad to see your reply.
- (2 models) Your daily text from me – a favour this time
- (2 models) Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords,ATM/SMS PIN thru email. Never share your password with anybody.
