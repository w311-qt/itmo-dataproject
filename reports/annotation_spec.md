# Annotation Specification: Topic Classification

## Task Description

Classify each news text into exactly one of the following topic categories.
Read the full text and assign the most appropriate label based on the primary topic.

## Label Definitions

### World
**Definition**: International news, geopolitics, wars, diplomacy, foreign affairs, global events.

**Examples**:
- "Bangladesh paralysed by strikes Opposition activists have brought many towns and cities in Bangladesh to a halt, the day after 18 people died in explo..."
- "Will Putin #39;s Power Play Make Russia Safer? Outwardly, Russia has not changed since the barrage of terrorist attacks that culminated in the school ..."
- "S African TV in beheading blunder Public broadcaster SABC apologises after news bulletin shows footage of American beheaded in Iraq...."

### Sports
**Definition**: Athletic competitions, match results, player transfers, tournaments, fitness, Olympics.

**Examples**:
- "Desiring Stability Redskins coach Joe Gibbs expects few major personnel changes in the offseason and wants to instill a culture of stability in Washin..."
- "Mutombo says he #39;s being traded to Rockets; will back up, mentor &lt;b&gt;...&lt;/b&gt; Dikembe Mutombo, 38, has agreed to a sign-and-trade deal th..."
- "They #146;re in the wrong ATHENS -- Matt Emmons was focusing on staying calm. He should have been focusing on the right target...."

### Business
**Definition**: Economy, markets, stocks, companies, finance, trade, corporate news, startups.

**Examples**:
- "Economy builds steam in KC Fed district The economy continued to strengthen in September and early October in the Great Plains and Rocky Mountain regi..."
- "RBC Centura CEO steps down RALEIGH, NC - The head of RBC Centura Bank has stepped down, and his successor will run the bank out of Raleigh rather than..."
- "Oracle acquisition of PeopleSoft leads flurry of deals NEW YORK (CBS.MW) -- US stocks closed higher Monday, with the Dow Jones Industrial Average endi..."

### Sci/Tech
**Definition**: Science discoveries, technology products, software, space, AI, gadgets, research.

**Examples**:
- "U2 pitches for Apple New iTunes ads airing during baseball games Tuesday will feature the advertising-shy Irish rockers...."
- "A Cosmic Storm: When Galaxy Clusters Collide Astronomers have found what they are calling the perfect cosmic storm, a galaxy cluster pile-up so powerf..."
- "Computer Assoc. Cuts 800 Jobs Worldwide (AP) AP - Computer Associates International Inc. announced a restructuring plan Wednesday that would reduce it..."

## Boundary Cases

- **Tech company earnings** → Business (financial focus), not Sci/Tech
- **Sports team sold/acquired** → Business (transaction focus), not Sports
- **International sports event** → Sports (competition focus), not World
- **Government tech regulation** → Sci/Tech if about technology impact, World if about politics
- **Health/Medical breakthroughs** → Sci/Tech
- **Economic sanctions** → World (geopolitics focus)

## Instructions

1. Read the full text before labeling
2. Choose the single most relevant category
3. If uncertain, pick the category covering the primary topic of the text
4. Flag texts that are ambiguous or don't fit any category