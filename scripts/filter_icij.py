# Stream OpenSanctions default entities and keep only entities linked to ICIJ Offshore Leaks IDs.
import sys, json
n=kept=0
with open('icij_linked_entities.jsonl','w') as out:
    for line in sys.stdin:
        n+=1
        if 'icij' not in line: continue
        e=json.loads(line)
        refs=[r for r in e.get('referents',[])+[e['id']] if r.startswith('icij')]
        if not refs and 'ext_icij_offshoreleaks' not in e.get('datasets',[]): continue
        kept+=1
        out.write(json.dumps({'id':e['id'],'schema':e['schema'],'target':e.get('target'),
          'datasets':e.get('datasets'),'icij_refs':refs,'topics':e['properties'].get('topics',[]),
          'name':e.get('caption'),'first_seen':e.get('first_seen')})+'\n')
print('scanned',n,'kept',kept,file=sys.stderr)
