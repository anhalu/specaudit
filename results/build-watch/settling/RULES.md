# Rules for the settling agent (section 6 of the plan, word for word)

By plain requests to a server of the accused build with the same start line. Nothing but the answers counts; not the check, not its page.
1. The settling agent gets the build, the start line, and for each accusation the endpoint, the accused value and the other values that were on. **It does not get the check's reasons, numbers or pages.** It gets the answers of the plain requests of section 4 and may write further requests, at most 400 per accusation, which are sent for it and saved.
2. **True:** a request with the value gets an answer that a server applying the value gives with a chance below 1 in 1,000,000 (over all its repeats), or a refusal of a value inside its documented range; **and** the same request passes with the value written in another way, at another endpoint, or on another server where the value is known to work. That control shows that the request itself is sound.
3. **False:** at least 100 answers to requests with the accused value, at the accused endpoint, with the accused other values on, are all as asked, and the settling agent shows by the control that the same requests would have shown the value missing.
4. **Open:** everything else, also a disagreement between the settling agent and me. Open is never counted as true.
5. A known accusation is settled by the plain requests of its own build alone; if these do not show it, it goes to the settling agent.
6. **Added on the lead's order on 26 December, commit 60b1cfb6 of 22:02Z,** before the counted run of any vLLM build had answered and before anybody read about one, for values that a server seems to ignore:
   - The settling is about the effect alone. **True:** the server answers 200, gives no warning in the answer, and the plain requests show that the value has no effect. **False:** they show that it is applied. **Open:** everything else. The limits of points 2 and 3 hold.
   - Only after that, and only by the settling agent, the documentation and the source of that build are read for one question: do they say that the value is ignored in this configuration? If so, the outcome is **"true, documented"**, a class of its own: neither a new defect nor a false accusation. It is printed apart.
   - Last, the commit that changed it is looked up, to say since which day, and whether upstream meant it so.
   - **One cause counts once.** The same value on many builds, endpoints and servers is one finding, "seen on n builds". The first build of the window that shows it is named, so our runs date the change before anybody looks it up. The rate of false accusations stays per build and server.
7. The outcome does not change later by reading, except for the class "documented" of point 6. If a public repair or issue later speaks for or against it, that is written beside it.

