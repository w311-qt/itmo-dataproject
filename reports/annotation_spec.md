# Annotation Specification: Topic Classification

## Task
Classify each news text into exactly one topic category.

## Labels

### World
**Definition**: International news, geopolitics, wars, diplomacy, foreign affairs.

**Examples**:
- "Explosion Rocks Baghdad Neighborhood BAGHDAD, Iraq, August 24 -- A car bomb exploded near the gate of a US-funded Iraqi television network in Baghdad ..."
- "BBC reporters' log BBC correspondents record events in the Middle East and their thoughts as the funeral of the Palestinian leader Yasser Arafat takes..."
- "Israel welcomes Rice nomination; Palestinians wary Israel on Tuesday warmly welcomed the naming of Condoleezza Rice as America #39;s top diplomat, but..."

### Sports
**Definition**: Athletic competitions, match results, transfers, tournaments, fitness.

### Business
**Definition**: Economy, markets, stocks, companies, finance, trade, startups.

**Examples**:
- "US house sales fall in July Sales of non-new houses in the US fell last month but still exceeded analyst forecasts...."
- "DJ to acquire MarketWatch Dow Jones  amp; Co., publisher of the Wall Street Journal, says it has agreed to buy online news site MarketWatch Inc. in a ..."
- "Dollar hits new low on Snow speech The United States supports a  quot;strong dollar, quot; Treasury Secretary John Snow said, while suggesting the Bus..."

### Sci/Tech
**Definition**: Science discoveries, technology, software, AI, gadgets, research.

**Examples**:
- "Gartner optimistic about chip numbers But that optimism isn #39;t matched by Infineon, which said that while the market worldwide remains buoyant, the..."
- "Fossil Indicates Brown Bears Went South CALGARY, Alberta - A fossilized jaw found in an Alberta gravel pit may have cleared up a mystery for researche..."
- "Cryptic responds! As reported by The Associated Press, Marvel Enterprises Inc. and Marvel Characters, Inc. have sued NCsoft Corporation and Cryptic St..."

## Boundary Cases
- Tech company earnings → Business (not Sci/Tech)
- Sports team acquisition → Business (not Sports)
- Government tech regulation → Sci/Tech if about tech impact, World if politics
- Health/Medical breakthroughs → Sci/Tech

## Instructions
1. Read the full text
2. Choose the single most relevant category
3. Flag ambiguous texts