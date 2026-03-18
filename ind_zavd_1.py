import math
import random
import matplotlib.pyplot as plt
# -----------------------------------------------------------

def generate_sample(n, a, b):
    return [random.randint(a, b) for _ in range(n)]

# -----------------------------------------------------------

def ordered_sample(data):
    return sorted(data)

# -----------------------------------------------------------

def frequences(data):
    data_ordered = ordered_sample(data)
    freq = {}
    for item in data_ordered:
        if item in freq:
            freq[item] += 1
        else:
            freq[item] = 1
    return freq

# -----------------------------------------------------------

def relative_frequencies(data, n):
    rel_freq = {}
    for key in data:
        rel_freq[key] = data[key] / n
    return rel_freq

# -----------------------------------------------------------

def sample_distribution_function(data):
    freq_dict = frequences(data)
    rel_freq_dict = relative_frequencies(freq_dict, len(data))
    sdf = {}
    current_sum = 0
    for key in sorted(rel_freq_dict.keys()):
        current_sum += rel_freq_dict[key]
        sdf[key] = current_sum
    return sdf

# -----------------------------------------------------------

def modes(data):
    data_frequences = frequences(data)
    max_freq = None

    for key in data_frequences:
        if max_freq is None or data_frequences[key] > max_freq:
            max_freq = data_frequences[key]

    sample_modes = []

    for key in data_frequences:
        if data_frequences[key] == max_freq:
            sample_modes.append(key)

    return sample_modes

# -----------------------------------------------------------

def median(data):
    data_ordered_sample = ordered_sample(data)
    n = len(data_ordered_sample)
    mid = n // 2
    if n % 2 == 1:
        return data_ordered_sample[mid]
    else:
        return (data_ordered_sample[mid - 1] + data_ordered_sample[mid]) / 2

# -----------------------------------------------------------

def mean(data):
    n = len(data)
    total = 0
    for value in data:
        total += value
    return total / n

# -----------------------------------------------------------

def sample_init_moment(data, pow):
    n = len(data)
    total = 0
    for value in data:
        total += value ** pow
    return total / n

# -----------------------------------------------------------

def sample_mu2(data):
    return sample_init_moment(data, 2) - sample_init_moment(data, 1) ** 2

# -----------------------------------------------------------

def sample_mu3(data):
    m1 = sample_init_moment(data, 1)
    m2 = sample_init_moment(data, 2)
    m3 = sample_init_moment(data, 3)
    return m3 - 3 * m1 * m2 + 2 * (m1 ** 3)

# -----------------------------------------------------------

def sample_mu4(data):
    m1 = sample_init_moment(data, 1)
    m2 = sample_init_moment(data, 2)
    m3 = sample_init_moment(data, 3)
    m4 = sample_init_moment(data, 4)
    return m4 - 4 * m1 * m3 + 6 * (m1 ** 2) * m2 - 3 * (m1 ** 4)

# -----------------------------------------------------------

def sample_gamma1(data):
    return sample_mu3(data) / (math.sqrt(sample_mu2(data)) ** 3)

# -----------------------------------------------------------

def sample_gamma2(data):
    return sample_mu4(data) / (sample_mu2(data) ** 2) - 3

# -----------------------------------------------------------

def sample_range(data):
    data_ordered_sample = ordered_sample(data)
    return data_ordered_sample[-1] - data_ordered_sample[0]

# -----------------------------------------------------------

def dispersion(data):
    n = len(data)
    x_bar = mean(data)
    return sum((x - x_bar) ** 2 for x in data) / n

# -----------------------------------------------------------

def variance(data):
    n = len(data)
    x_bar = mean(data)
    return sum((x - x_bar) ** 2 for x in data) / (n - 1)

# -----------------------------------------------------------

def std(data):
    return math.sqrt(variance(data))

# -----------------------------------------------------------

def variation(data):
    x_bar = mean(data)
    if x_bar == 0:
        raise ValueError("Mean is zero, variation undefined")
    return std(data) / x_bar * 100

# -----------------------------------------------------------

def interval_grouping_frequences(data, h):
    
    xmin = min(data)
    xmax = max(data)

    # Number of intervals
    k = math.ceil((xmax - xmin) / h) + 1

    intervals = {}
    
    for i in range(k):
        left = xmin + i * h
        right = left + h
        intervals[(left, right)] = 0

    for x in data:
        # Find correct interval
        index = min(int((x - xmin) // h), k - 1)
        left = xmin + index * h
        right = left + h
        intervals[(left, right)] += 1

    return intervals

# -----------------------------------------------------------

def interval_grouping_relative_frequences(data, h):
    freq_dict = interval_grouping_frequences(data, h)
    return relative_frequencies(freq_dict, len(data))

# -----------------------------------------------------------

def interval_grouping_distribution_function(data, h):
    data_interval_relative_frequencies = interval_grouping_relative_frequences(data, h)
    igdf = {}
    sum = 0
    for key in data_interval_relative_frequencies:
        sum += data_interval_relative_frequencies[key]
        igdf[key] = sum
    return igdf

# -----------------------------------------------------------

def interval_grouping_mean(data, h):
    data_interval_grouping_relative_frequences = interval_grouping_relative_frequences(data, h)
    mean_val = 0
    for key in data_interval_grouping_relative_frequences:
        mean_val += data_interval_grouping_relative_frequences[key] * (key[0] + key[1]) / 2 
    return mean_val

# -----------------------------------------------------------

def interval_grouping_dispersion(data, h):
    data_interval_grouping_rel_freq = interval_grouping_relative_frequences(data, h)
    x_interval_bar = interval_grouping_mean(data, h) 
    disp_val = 0
    for key in data_interval_grouping_rel_freq:
        mid_point = (key[0] + key[1]) / 2
        disp_val += ((mid_point - x_interval_bar) ** 2) * data_interval_grouping_rel_freq[key] 
    return disp_val

# -----------------------------------------------------------

def plot_all_graphs(data, data_frequences, sdf, interval_freq, h):
    
    # Створюємо сітку 2 рядки на 2 стовпці
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Розпаковуємо осі для зручності
    ax1, ax2 = axes[0] # Верхній ряд
    ax3, ax4 = axes[1] # Нижній ряд

    # --- 1. Полігон частот (дискретний) ---
    x_discrete = sorted(data_frequences.keys())
    y_freq = [data_frequences[x] for x in x_discrete]
    ax1.plot(x_discrete, y_freq, marker='o', color='blue', linestyle='-')
    ax1.set_title("Полігон частот")
    ax1.set_xlabel("Значення (x_i)")
    ax1.set_ylabel("Частота (n_i)")
    ax1.grid(True, linestyle='--', alpha=0.6)

    # --- 2. Полігон відносних частот (дискретний) ---
    rel_freq = relative_frequencies(data_frequences, len(data))
    y_rel_freq = [rel_freq[x] for x in x_discrete]
    ax2.plot(x_discrete, y_rel_freq, marker='o', color='orange', linestyle='-')
    ax2.set_title("Полігон відносних частот")
    ax2.set_xlabel("Значення (x_i)")
    ax2.set_ylabel("Відносна частота (w_i)")
    ax2.grid(True, linestyle='--', alpha=0.6)

    # --- 3. Емпірична функція розподілу (F*) ---
    x_sdf = sorted(sdf.keys())
    y_sdf = [sdf[x] for x in x_sdf]
    x_steps = [x_sdf[0] - 1] + x_sdf + [x_sdf[-1] + 1]
    y_steps = [0] + y_sdf + [1]
    ax3.step(x_steps, y_steps, where='post', color='red', linewidth=2)
    ax3.set_title("Емпірична функція розподілу F*(x)")
    ax3.set_xlabel("Значення (x_i)")
    ax3.set_ylabel("F*(x)")
    ax3.set_ylim(-0.05, 1.05)
    ax3.grid(True, linestyle='--', alpha=0.6)

    # --- 4. Гістограма (інтервальний розподіл) ---
    intervals = list(interval_freq.keys())
    counts = list(interval_freq.values())
    left_edges = [it[0] for it in intervals]
    ax4.bar(left_edges, counts, width=h, align='edge', color='green', edgecolor='black', alpha=0.7)
    ax4.set_title("Гістограма (інтервальний розподіл)")
    ax4.set_xlabel("Інтервали")
    ax4.set_ylabel("Частота")
    ax4.grid(axis='y', linestyle='--')

    # Налаштування відступів між графіками
    plt.tight_layout()
    
    # Збереження всіх графіків в один PDF файл
    plt.savefig("all_statistical_plots.pdf")
    
    # Вивід на екран
    plt.show()

#-----------------------------------------------------------

def print_discrete_table(data_freq, rel_freq, sdf):
    print("\n" + "="*65)
    print(f"{'x_i (Variant)':^15} | {'n_i (Freq.)':^12} | {'w_i (Rel.Freq)':^12} | {'F*(x)':^12}")
    print("-" * 65)
    
    for x in sorted(data_freq.keys()):
        print(f"{x:^15} | {data_freq[x]:^12} | {rel_freq[x]:^12.4f} | {sdf[x]:^12.4f}")
    print("="*65)

# -----------------------------------------------------------

def print_interval_table(int_freq, int_rel_freq, int_sdf, h):
    print("\n" + "="*80)
    print(f"{'Interval [x_i; x_i+h)':^22} | {'Midpoint':^10} | {'n_i':^8} | {'w_i':^10} | {'F*(x)':^10}")
    print("-" * 80)
    
    for interval in sorted(int_freq.keys()):
        mid = (interval[0] + interval[1]) / 2
        print(f"{str(interval):^20} | {mid:^10.1f} | {int_freq[interval]:^8} | "
              f"{int_rel_freq[interval]:^10.4f} | {int_sdf[interval]:^10.4f}")
    print("="*80)

# -----------------------------------------------------------

def plot_interval_empirical_curve(int_sdf, h, xmin):
    """Будує кумуляту (ламана лінія) для інтервального розподілу."""
    plt.figure(figsize=(10, 6))
    
    x_coords = [xmin]
    y_coords = [0]
    
    for interval in sorted(int_sdf.keys()):
        x_coords.append(interval[1])
        y_coords.append(int_sdf[interval])
        
    plt.plot(x_coords, y_coords, marker='o', linestyle='-', color='purple', linewidth=2)
    plt.title("Кумулята (Емпірична функція інтервального розподілу)")
    plt.xlabel("Межі інтервалів (x)")
    plt.ylabel("F*(x)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig("interval_empirical_cumulate.pdf")
    plt.show()

# -----------------------------------------------------------
def interval_grouping_init_moment(data, h, pow):
    """Початковий момент k-го порядку для інтервального ряду."""
    rel_freq = interval_grouping_relative_frequences(data, h)
    moment = 0
    for interval, w_i in rel_freq.items():
        mid = (interval[0] + interval[1]) / 2
        moment += (mid ** pow) * w_i
    return moment

def interval_grouping_mu3(data, h):
    """Центральний момент 3-го порядку для інтервального ряду."""
    rel_freq = interval_grouping_relative_frequences(data, h)
    mean_i = interval_grouping_mean(data, h)
    mu3 = 0
    for interval, w_i in rel_freq.items():
        mid = (interval[0] + interval[1]) / 2
        mu3 += ((mid - mean_i) ** 3) * w_i
    return mu3

# -----------------------------------------------------------

def interval_grouping_mu4(data, h):
    """Центральний момент 4-го порядку для інтервального ряду."""
    rel_freq = interval_grouping_relative_frequences(data, h)
    mean_i = interval_grouping_mean(data, h)
    mu4 = 0
    for interval, w_i in rel_freq.items():
        mid = (interval[0] + interval[1]) / 2
        mu4 += ((mid - mean_i) ** 4) * w_i
    return mu4

# -----------------------------------------------------------

def interval_grouping_gamma1(data, h):
    """Асиметрія для інтервального ряду."""
    std_i = math.sqrt(interval_grouping_dispersion(data, h))
    return interval_grouping_mu3(data, h) / (std_i ** 3)

# -----------------------------------------------------------

def interval_grouping_gamma2(data, h):
    """Ексцес для інтервального ряду."""
    disp_i = interval_grouping_dispersion(data, h)
    return interval_grouping_mu4(data, h) / (disp_i ** 2) - 3

# -----------------------------------------------------------

def interval_grouping_mode_val(int_freq, h):
    # Знаходимо інтервал з максимальною частотою (модальний інтервал)
    max_n = max(int_freq.values())
    sorted_keys = sorted(int_freq.keys())
    
    # Шукаємо перший інтервал з максимальною частотою
    modal_interval = None
    idx = -1
    for i, key in enumerate(sorted_keys):
        if int_freq[key] == max_n:
            modal_interval = key
            idx = i
            break
            
    x_lower = modal_interval[0] # Нижня межа модального інтервалу
    n_mo = max_n                # Частота модального інтервалу
    
    # Частоти попереднього та наступного інтервалів
    n_prev = int_freq[sorted_keys[idx-1]] if idx > 0 else 0
    n_next = int_freq[sorted_keys[idx+1]] if idx < len(sorted_keys)-1 else 0
    
    # Формула моди для інтервального ряду
    mode_val = x_lower + h * (n_mo - n_prev) / ((n_mo - n_prev) + (n_mo - n_next))
    return mode_val

 #-----------------------------------------------------------

 
def interval_grouping_range_val(int_freq):
    sorted_keys = sorted(int_freq.keys())
    # Різниця між кінцем останнього інтервалу та початком першого
    return sorted_keys[-1][1] - sorted_keys[0][0]

# Main

data=[23, 42, 35, 44, 31, 5, 28, 33, 42, 27, 25, 25, 11, 27, 41, 26, 30, 34, 29, 12, 14, 22, 31, 44, 22, 30, 22, 1, 20, 24, 16, 15, 36, 24, 0, 26, 10, 31, 34, 41, 28, 1, 8, 19, 39, 44, 19, 18, 44, 6, 25, 35, 35, 5, 18, 27, 44, 14, 10, 45, 31, 13, 27, 25, 42, 11, 25, 34, 30, 32, 15, 23, 41, 19, 31, 13, 9, 21, 36, 29, 12, 0, 10, 40, 23, 42, 11, 17, 31, 20, 21, 43, 17, 42, 39, 1, 6, 28, 3, 33, 41, 20, 37, 15, 23, 9, 39, 2, 7, 10, 25, 33, 20, 12, 25, 28, 2, 31, 11, 9]
# n = int(input("Enter sample size (n): "))
# a = int(input("Enter lower bound (a): "))
# b = int(input("Enter upper bound (b): "))
# h = int(input("Enter groupping step (h): "))
n = len(data)
a = min(data)
b = max(data)
h = 5


if (a > b) or (n <= 1) or (h <= 0):
    print("Error")
else:
    # data = generate_sample(n, a, b)
    data_ordered = ordered_sample(data)
    data_frequences = frequences(data)
    data_relative_frequences = relative_frequencies(data_frequences, len(data)) 
    data_sample_distribution = sample_distribution_function(data)
    data_modes = modes(data)
    data_median = median(data)
    data_mean = mean(data)
    data_range = sample_range(data)
    data_dispersion = dispersion(data)
    data_variance = variance(data)
    data_std = std(data)
    data_variation = variation(data)

    data_m1 = sample_init_moment(data, 1)
    data_m2 = sample_init_moment(data, 2)
    data_m3 = sample_init_moment(data, 3)
    data_m4 = sample_init_moment(data, 4)

    data_mu2 = sample_mu2(data)
    data_mu3 = sample_mu3(data)
    data_mu4 = sample_mu4(data)

    data_gamma1 = sample_gamma1(data)
    data_gamma2 = sample_gamma2(data)
        
    data_interval_grouping_frequences = interval_grouping_frequences(data, h)
    data_interval_grouping_relative_frequences = interval_grouping_relative_frequences(data, h)
    data_interval_grouping_distribution_function = interval_grouping_distribution_function(data, h)
    data_interval_grouping_mean = interval_grouping_mean(data, h)
    data_interval_grouping_dispersion = interval_grouping_dispersion(data, h)
    
    print("\nRandom sample:")
    print(data)

    print("\nOrdered sample:")
    print(data_ordered)

    print("\nSample frequences:")
    print(data_frequences)

    print("\nSample relative frequences:") # Відносні частоти
    print(data_relative_frequences)

    print("\nSample distribution:") 
    print(data_sample_distribution)

    print("\nSample mode:") # Мода
    print(data_modes)

    print("\nSample median:") # Медіана
    print(data_median)

    print("\nSample range:") # Розмах
    print(data_range)

    print("\nSample mean:") # Середнє вибіркове
    print(data_mean)

    print("\nSample dispersion:") # Вибіркова дисперсія
    print(data_dispersion)

    print("\nSample variance:") # Варіанса
    print(data_variance)

    print("\nSample standard deviation:") # середнє квадратичне відхилення
    print(data_std)

    print("\nSample variation:") # Варіація
    print(data_variation)

    print("\nSample initial moments m1, m2, m3, m4:") # Початкові моменти
    print(data_m1, " ", data_m2, " ", data_m3, " ", data_m4)

    print("\nSample mu2, mu3, mu4:") # Центральні моменти
    print(data_mu2, " ", data_mu3, " ", data_mu4)

    print("\nSample gamma1 and gamma2:") # Асиметрія та ексцес
    print(data_gamma1, " ", data_gamma2)

    print("\nSample interval grouping frequences:") # Частоти інтервального розподілу
    print(data_interval_grouping_frequences)

    print("\nSample interval grouping relative frequences:") # Відносні частоти інтервального розподілу
    print(data_interval_grouping_relative_frequences)

    print("\nSample interval grouping distribution function:") # Емпірична функція для згрупованих даних
    print(data_interval_grouping_distribution_function)

    print("\nSample interval grouping mean:") # Середнє для інтервального розподілу
    print(data_interval_grouping_mean)

    print("\nSample interval grouping dispersion:") # Дисперсія для інтервального розподілу
    print(data_interval_grouping_dispersion)

    print("\n--- DISCRETE DISTRIBUTION ---") # Дискретний розподіл
    print_discrete_table(data_frequences, data_relative_frequences, data_sample_distribution)

    print("\n--- INTERVAL DISTRIBUTION (h={}) ---".format(h)) # Інтервальний розподіл
    print_interval_table(data_interval_grouping_frequences, 
                         data_interval_grouping_relative_frequences, 
                         data_interval_grouping_distribution_function, h)

    plot_all_graphs(data, data_frequences, data_sample_distribution, data_interval_grouping_frequences, h)
    
    i_mean = interval_grouping_mean(data, h)
    i_disp = interval_grouping_dispersion(data, h)

    
    xmin_val = min(data)
    plot_interval_empirical_curve(data_interval_grouping_distribution_function, h, xmin_val)


# Розрахунок характеристик форми для інтервального ряду
    i_gamma1 = interval_grouping_gamma1(data, h)
    i_gamma2 = interval_grouping_gamma2(data, h)
    i_m1 = interval_grouping_init_moment(data, h, 1)
    i_m2 = interval_grouping_init_moment(data, h, 2)
    i_mu3 = interval_grouping_mu3(data, h)
    i_mu4 = interval_grouping_mu4(data, h)
    i_m3 = interval_grouping_init_moment(data, h, 3)
    i_m4 = interval_grouping_init_moment(data, h, 4)
    i_mode = interval_grouping_mode_val(data_interval_grouping_frequences, h) 
    # Розрахунок медіани та розмаху для інтервального ряду
    
    
    

    print("\n--- INTERVAL CHARACTERISTICS ---")
    # Розрахунок моди для інтервального ряду
    
    print(f"\nInterval grouping mode: {i_mode:.4f}")
    print(f"Interval Mean: {i_m1:.4f}")
    print(f"Interval Dispersion (mu2): {i_m2 - i_m1**2:.4f}")
    print(f"Interval mu3: {i_mu3:.4f}")
    print(f"Interval mu4: {i_mu4:.4f}")
    print(f"Interval Gamma1 (Skewness): {i_gamma1:.4f}")
    print(f"Interval Gamma2 (Kurtosis): {i_gamma2:.4f}")
    print("\nInterval grouping dispersion:") # Інтервальна дисперсія (D*)
    print(data_interval_grouping_dispersion)
    data_interval_grouping_variance = data_interval_grouping_dispersion * n / (n - 1)
    print("\nInterval grouping variance:") 
    print(data_interval_grouping_variance)

    data_interval_grouping_std = math.sqrt(data_interval_grouping_variance)
    print("\nInterval grouping standard deviation:") # Інтервальний стандарт (s*)
    print(data_interval_grouping_std)

    # Коефіцієнт варіації для інтервалів
    data_interval_grouping_variation = data_interval_grouping_std / data_interval_grouping_mean * 100
    print("\nInterval grouping variation:") # Інтервальна варіація (v*)
    print(data_interval_grouping_variation)
    print("\nInterval initial moments m1, m2, m3, m4:") # Інтервальні початкові моменти
    print(i_m1, " ", i_m2, " ", i_m3, " ", i_m4)

