"""CPU throughput on generated probes only. No fit or quality measurements."""

from core import *
import time

PROBES = (
    "Please send the receipt for order {} when the entire shipment arrives.",
    "Bitte schick die Rechnung für Auftrag {} erst, wenn alle Pakete da sind.",
    "La demande de correction du dossier {} est annulée depuis ce matin.",
    "Ho già inviato la conferma per la prenotazione {} questa mattina.",
)


def run():
    torch.set_num_threads(2)
    encoder = Encoder(HERE/"assets",12)
    strings = [PROBES[i%4].format(10000+i) for i in range(768)]
    encoder.encode(strings[:48],DEPTHS)
    counts = [len(encoder.piece_ids(s)) for s in strings]
    start = time.perf_counter()
    vectors = encoder.encode(strings,DEPTHS)
    elapsed = time.perf_counter()-start
    result=dict(threads=torch.get_num_threads(),unique_sentences=len(strings),tokens=sum(counts),
                elapsed=elapsed,tokens_per_second=sum(counts)/elapsed,
                sentences_per_second=len(strings)/elapsed)
    small = Encoder(HERE/"assets",4)
    direct = small.encode(strings[:48],[4])[4]
    result["max_delta4"]=max((v-vectors[4][s]).abs().max().item() for s,v in direct.items())
    assert result["max_delta4"]<.001
    print(result)
    write(HERE/"throughput.json",result)


if __name__=="__main__":
    run()
