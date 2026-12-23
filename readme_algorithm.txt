KULLANILAN ALGORİTMALAR
1. Random Search (Rastgele Arama)

Nasıl çalışır: Her jenerasyonda rastgele çözümler üretir
Avantajları: Basit, hızlı, arama uzayını geniş tarar
Dezavantajları: Yönlendirme yok, kaliteli çözüm garantisi yok

2. NSGA-II (Non-dominated Sorting Genetic Algorithm II)

Nasıl çalışır:

Pareto sıralaması ile çözümleri katmanlara ayırır
Crowding distance ile çeşitliliği korur
Çaprazlama (SBX) ve mutasyon (PM) operatörleri kullanır


Parametre: η=15 (crossover), η=20 (mutation)
En iyi performans: Bu problemde en başarılı algoritma

3. NSGA-III (NSGA-II'nin referans nokta tabanlı versiyonu)

Nasıl çalışır: 91 referans noktası kullanarak çözümleri yönlendirir
Parametre: η=20 (crossover), η=25 (mutation)
Sorun: Bu problemde erken yakınsamaya uğradı

4. SPEA2 (Strength Pareto Evolutionary Algorithm 2)

Nasıl çalışır:

Her çözüme "kuvvet" değeri atar
Arşiv (archive) mekanizması kullanır
Archive boyutu: 100


Sorun: Bu problemde tek çözüme yakınsadı

5. MOEA/D (Multi-Objective Evolutionary Algorithm based on Decomposition)

Nasıl çalışır:

Problemi alt problemlere ayırır (decomposition)
PBI (Penalty-based Boundary Intersection) kullanır
Komşuluk: 15


Sorun: 91 çözüm üretti ama hiçbiri Pareto-optimal değil