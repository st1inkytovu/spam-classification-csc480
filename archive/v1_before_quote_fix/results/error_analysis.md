# Error analysis (100% training data, training seed 0, perturbed copy seed 1001)

Counts (test set: 131 spam, 903 ham):

| model      | perturbation   |   spam_evaded_baseline |   of_which_caught_by_char_aug |   spam_evaded_char_aug |   ham_newly_flagged_baseline |   ham_newly_flagged_char_aug |
|:-----------|:---------------|-----------------------:|------------------------------:|-----------------------:|-----------------------------:|-----------------------------:|
| logreg     | sub            |                      5 |                             2 |                      4 |                            2 |                            7 |
| logreg     | space          |                      5 |                             4 |                      2 |                            4 |                            2 |
| logreg     | typo           |                      5 |                             4 |                      2 |                            4 |                            9 |
| svm        | sub            |                      6 |                             2 |                      5 |                            4 |                            2 |
| svm        | space          |                      6 |                             2 |                      4 |                            2 |                            1 |
| svm        | typo           |                      4 |                             2 |                      2 |                            3 |                            3 |
| charlr     | sub            |                      3 |                             1 |                      3 |                            0 |                            0 |
| charlr     | space          |                      2 |                             0 |                      2 |                            1 |                            0 |
| charlr     | typo           |                      3 |                             1 |                      3 |                            0 |                            0 |
| distilbert | sub            |                      1 |                             1 |                      0 |                           11 |                            5 |
| distilbert | space          |                     10 |                            10 |                      3 |                            0 |                            0 |
| distilbert | typo           |                      3 |                             3 |                      4 |                            0 |                            0 |


## LR (word TF-IDF), `sub`: spam caught clean but missed perturbed (baseline)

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

## LR (word TF-IDF), `space`: spam caught clean but missed perturbed (baseline)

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

## SVM (word TF-IDF), `sub`: spam caught clean but missed perturbed (baseline)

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

## SVM (word TF-IDF), `space`: spam caught clean but missed perturbed (baseline)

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

## LR (char n-gram), `sub`: spam caught clean but missed perturbed (baseline)

- clean: Check Out Choose Your Babe Videos @ sms.shsex.netUN fgkslpoPW fgkslpo
  - perturbed: Check Out Choose Y0ur Babe Videos @ sm$.sh5ex.netUN fgkslpoPW fgkslpo
  - caught by char-aug model
- clean: RECPT 1/3. You have ordered a Ringtone. Your order is being processed...
  - perturbed: R3CPT 1/3. You have ordered a Ringt0n3. Your 0rder is being processed...
  - also missed by char-aug model
- clean: ringtoneking 84484
  - perturbed: rin9t0neking 84484
  - also missed by char-aug model

## LR (char n-gram), `space`: spam caught clean but missed perturbed (baseline)

- clean: Babe: U want me dont u baby! Im nasty and have a thing 4 filthyguys. Fancy a rude time with a sexy bitch. How about we go slo n hard! Txt XXX SLO(4msg
  - perturbed: Babe: U want me dont u baby! Im nasty an d have a thi ng 4 filthyguys. Fancy a rude ti me with a s exy bitch. How about we go s lo n ha rd! Txt XX X S
  - also missed by char-aug model
- clean: ringtoneking 84484
  - perturbed: rin gtoneking 84484
  - also missed by char-aug model

## DistilBERT, `sub`: spam caught clean but missed perturbed (baseline)

- clean: Win the newest “Harry Potter and the Order of the Phoenix (Book 5) reply HARRY, answer 5 questions - chance to be the first among readers!
  - perturbed: W!n the newest “Harry P0tter and 7he Order of 7he Phoenix (Book 5) rep|y HARRY, answer 5 questions - chance to be the first am0ng readers!
  - caught by char-aug model

## DistilBERT, `space`: spam caught clean but missed perturbed (baseline)

- clean: Had your contract mobile 11 Mnths? Latest Motorola, Nokia etc. all FREE! Double Mins & Text on Orange tariffs. TEXT YES for callback, no to remove fro
  - perturbed: Had your contr act mobile 11 Mnths? Latest Motorola, Nokia etc. all FREE! Dou ble Mins & Text on Orange tariffs. TE XT YES for callba ck, no to remov 
  - caught by char-aug model
- clean: FREEMSG: Our records indicate you may be entitled to 3750 pounds for the Accident you had. To claim for free reply with YES to this msg. To opt out te
  - perturbed: FREEMSG: Our records indic ate yo u may be ent itled to 3750 pounds f or th e Accident you had. To claim for free reply with YES to this msg. To o pt 
  - caught by char-aug model
- clean: Orange brings you ringtones from all time Chart Heroes, with a free hit each week! Go to Ringtones & Pics on wap. To stop receiving these tips reply S
  - perturbed: O range bri ngs you ringtones from all time Chart Heroes, with a free h it each week! Go to R ingtones & Pi cs on wap. To st op receiving these tips r
  - caught by char-aug model
- clean: important information 4 orange user . today is your lucky day!2find out why log onto http://www.urawinner.com THERE'S A FANTASTIC SURPRISE AWAITING YO
  - perturbed: important information 4 orange user . today is you r lucky d ay!2find out why l og on to ht tp://www.urawinner.com THERE'S A FANTASTIC S URPRISE A WAI
  - caught by char-aug model

## Clean-test spam missed by every baseline model

- Hello. We need some posh birds and chaps to user trial prods for champneys. Can i put you down? I need your address and dob asap. Ta r
- Latest News! Police station toilet stolen, cops have nothing to go on!
- In The Simpsons Movie released in July 2007 name the band that died at the start of the film? A-Green Day, B-Blue Day, C-Red Day. (Send A, B or C)
- Oh my god! I've found your number again! I'm so glad, text me back xafter this msgs cst std ntwk chg £1.50
- Money i have won wining number 946 wot do i do next

## Clean-test ham flagged as spam by at least two baseline models

- (2 models) I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to  &lt;#&gt;
- (3 models) Hi! You just spoke to MANEESHA V. We'd like to know if you were satisfied with the experience. Reply Toll Free with Yes or No.
- (2 models) Dont you have message offer
- (2 models) Glad to see your reply.
- (2 models) Your daily text from me – a favour this time
