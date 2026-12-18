# Handwritten digit classifier using the nearest neighbour algorithm.
# Reads two data sets of handwritten digits (dataSet1.csv and dataSet2.csv).
# Each row holds 64 pixel values from an 8x8 image of a digit, followed by
# the digit it shows (0 to 9). Every test image is compared with every
# training image, and it gets the label of the closest one, measured by
# squared Euclidean distance.

# The program uses two-fold cross-validation. It trains on the first set
# and tests on the second, then swaps them. It prints the accuracy of each
# fold and the average of the two.

# References
# Fix, E. and Hodges, J. L. (1951) 'Discriminatory analysis. Nonparametric
# discrimination: consistency properties', Technical Report 4, USAF School
# of Aviation Medicine, Randolph Field, Texas.
# Cover, T. M. and Hart, P. E. (1967) 'Nearest neighbor pattern
# classification', IEEE Transactions on Information Theory, 13(1), pp. 21-27.
# Cortes, C. and Vapnik, V. (1995) 'Support-vector networks', Machine
# Learning, 20(3), pp. 273-297.
# Platt, J. C. (1998) 'Sequential minimal optimization: a fast algorithm for
# training support vector machines', Technical Report MSR-TR-98-14,
# Microsoft Research.
# Ng, A. 'CS229 Lecture notes: Support Vector Machines', Stanford University.
# Hsu, C.-W. and Lin, C.-J. (2002) 'A comparison of methods for multiclass
# support vector machines', IEEE Transactions on Neural Networks, 13(2),
# pp. 415-425.

import csv
import math
import random

SVM_C = 10.0             # Penalty for misclassified training samples
RBF_GAMMA = 0.002        # How far one sample's influence reaches
SMO_TOLERANCE = 0.001    # How far from the ideal a sample may be
SMO_MAX_PASSES = 5       # Stop after this many passes with no change
ALPHA_CHANGE_THRESHOLD = 0.00001  # Ignore alpha changes smaller than this
POSITIVE_CLASS = 1.0     # Target for the first digit of a pair
NEGATIVE_CLASS = -1.0    # Target for the second digit of a pair
RANDOM_SEED = 0          # Fixed seed so results can be repeated
RUN_BASELINE = True      # 1-NN two-fold test with confusion matrices
RUN_KNN = False          # k-NN table for every distance and k value
RUN_SVM = True           # One-vs-one RBF SVM two-fold test
SUPPORT_VECTOR_THRESHOLD = 1e-8  # Alphas below this count as zero
                                 # (rounding error)

NUM_FEATURES = 64        # Pixel values per image (8 x 8 grid)
LABEL_COLUMN = 64        # Index of the column holding the digit label
                         # (the 65th column)
NUM_CLASSES = 10         # Number of possible labels (digits 0 to 9)
FIRST_DATA_FILE = "dataSet1.csv"    # First data set (training set in fold 1,
                                    # test set in fold 2)
SECOND_DATA_FILE = "dataSet2.csv"   # Second data set (test set in fold 1,
                                    # training set in fold 2)
PERCENT = 100            # Converts a fraction into a percentage
NUM_FOLDS = 2            # Number of cross-validation folds, used to
                         # average the results
NO_LABEL = -1            # Placeholder meaning no neighbour found yet
FIRST_ROW = 0            # Index of the first row in a data set
COLUMN_WIDTH = 5         # Characters per column when printing the matrix
ROW_LABEL = "True\\Pred" # Header for the first column (\\ prints a single
                         # backslash)
K_VALUES = [1, 3, 5, 7]  # Neighbour counts to test (odd numbers reduce ties)


def load_data_set(file_name):
    # Read a CSV data set and return its pixel features and digit labels.
    features = []
    labels = []
    with open(file_name, newline="") as data_file:
        for current_row in csv.reader(data_file):
            pixel_values = [float(value)
                            for value in current_row[:NUM_FEATURES]]
            features.append(pixel_values)
            labels.append(int(current_row[LABEL_COLUMN]))
    return features, labels


def print_data_set_summary(set_name, features, labels):
    # Print the row count and the first row's pixels and label for a data
    # set, to check that it loaded correctly.
    print(set_name + ": " + str(len(features)) + " rows")
    print("  First row pixels: " + str(features[FIRST_ROW]))
    print("  First row label:  " + str(labels[FIRST_ROW]))


def squared_euclidean_distance(first_sample, second_sample):
    # Return the squared Euclidean distance between two samples.
    # The square root is skipped because it doesn't change which sample is
    # closest, and leaving it out saves time on every comparison.

    total = 0.0
    for first_value, second_value in zip(first_sample, second_sample):
        difference = first_value - second_value
        total += difference * difference
    return total


def manhattan_distance(first_sample, second_sample):
    # Return the Manhattan (city block) distance between two samples:
    # the sum of the absolute differences between their values.
    total = 0.0
    for first_value, second_value in zip(first_sample, second_sample):
        total += abs(first_value - second_value)
    return total


def cosine_distance(first_sample, second_sample):
    # Return 1 minus the cosine similarity of two samples.

    # 0 means the samples point in the same direction, and larger values mean
    # they are less alike. Only the pattern of the values matters, not
    # their size.

    dot_product = 0.0
    first_squares = 0.0
    second_squares = 0.0
    for first_value, second_value in zip(first_sample, second_sample):
        dot_product += first_value * second_value
        first_squares += first_value * first_value
        second_squares += second_value * second_value
    first_length = math.sqrt(first_squares)
    second_length = math.sqrt(second_squares)
    return 1 - dot_product / (first_length * second_length)


def find_sorted_neighbours(test_sample, train_features, train_labels,
                           distance_function):
    # Return a list of (distance, label) pairs for every training sample,
    # sorted from closest to furthest from test_sample.
    neighbours = []
    for train_sample, train_label in zip(train_features, train_labels):
        current_distance = distance_function(test_sample, train_sample)
        neighbours.append((current_distance, train_label))
    neighbours.sort()
    return neighbours


def vote_k_nearest(sorted_neighbours, neighbour_count):
    # Return the most common label among the neighbour_count closest
    # neighbours.
    # If several labels tie on votes, the one belonging to the closest
    # neighbour wins.

    votes = [0] * NUM_CLASSES
    for distance, label in sorted_neighbours[:neighbour_count]:
        votes[label] += 1
    highest_vote = max(votes)
    for distance, label in sorted_neighbours[:neighbour_count]:
        if votes[label] == highest_vote:
            return label


def classify_nearest_neighbour(test_sample, train_features, train_labels):
    # Predict the label of test_sample by finding the closest training sample.
    best_distance = float("inf")
    best_label = NO_LABEL
    for train_sample, train_label in zip(train_features, train_labels):
        current_distance = squared_euclidean_distance(test_sample,
                                                      train_sample)
        if current_distance < best_distance:
            best_distance = current_distance
            best_label = train_label
    return best_label


def create_confusion_matrix():
    # Return an empty NUM_CLASSES x NUM_CLASSES confusion matrix filled
    # with zeros.
    return [[0] * NUM_CLASSES for row_index in range(NUM_CLASSES)]


def run_fold(train_features, train_labels, test_features, test_labels):
    # Classify every test sample and return a confusion matrix of the results.
    # Rows are the true digits and columns are the predicted digits, so
    # confusion_matrix[3][8] counts how many 3s were predicted as 8.
    confusion_matrix = create_confusion_matrix()
    for test_sample, true_label in zip(test_features, test_labels):
        predicted_label = classify_nearest_neighbour(test_sample,
                                                     train_features,
                                                     train_labels)
        confusion_matrix[true_label][predicted_label] += 1
    return confusion_matrix


def run_knn_fold(train_features, train_labels, test_features, test_labels,
                 distance_function):
    # Classify every test sample with k-nearest neighbours for each
    # neighbour count in K_VALUES.
    # Returns one confusion matrix per k value, in the same order as K_VALUES.
    # The neighbours are sorted once per test sample and reused for every k.

    matrices = [create_confusion_matrix() for k_value in K_VALUES]
    for test_sample, true_label in zip(test_features, test_labels):
        sorted_neighbours = find_sorted_neighbours(
            test_sample, train_features, train_labels, distance_function
        )
        for k_index, neighbour_count in enumerate(K_VALUES):
            predicted_label = vote_k_nearest(sorted_neighbours,
                                             neighbour_count)
            matrices[k_index][true_label][predicted_label] += 1
    return matrices


# ===== SVM =====


def rbf_kernel(first_sample, second_sample):
    # Return the RBF (Gaussian) kernel value for two samples: 1 when they are
    # identical, falling towards 0 the further apart they are.
    squared_distance = squared_euclidean_distance(first_sample, second_sample)
    return math.exp(-RBF_GAMMA * squared_distance)


def build_kernel_matrix(samples):
    # Return a square matrix where row r, column c holds the kernel value
    # between samples[r] and samples[c].
    kernel_matrix = []
    for row_sample in samples:
        kernel_row = []
        for column_sample in samples:
            kernel_row.append(rbf_kernel(row_sample, column_sample))
        kernel_matrix.append(kernel_row)
    return kernel_matrix


def decision_value(sample_index, alphas, targets, kernel_matrix, bias):
    # Return the SVM's output for training sample sample_index: positive
    # means the first digit of the pair, negative means the second. Only
    # samples with alpha above 0 (the support vectors) affect the result.
    total = bias
    for train_index, alpha in enumerate(alphas):
        if alpha > SUPPORT_VECTOR_THRESHOLD:
            kernel_value = kernel_matrix[train_index][sample_index]
            total += alpha * targets[train_index] * kernel_value
    return total


def train_binary_svm(kernel_matrix, targets):
    # Train a two-class SVM with simplified SMO and return (alphas, bias).
    # Each step picks a sample that breaks the SVM's rules, pairs it with a
    # random second sample and adjusts both alphas together. Training stops
    # after SMO_MAX_PASSES passes in a row with no alpha changing.
    random.seed(RANDOM_SEED)
    num_samples = len(targets)
    alphas = [0.0] * num_samples
    bias = 0.0
    passes = 0
    while passes < SMO_MAX_PASSES:
        num_changed = 0
        for first_index in range(num_samples):
            first_error = (decision_value(first_index, alphas, targets,
                                          kernel_matrix, bias)
                           - targets[first_index])

            # Skip samples that already meet the rules (within SMO_TOLERANCE)
            first_target = targets[first_index]
            breaks_upper = (first_target * first_error < -SMO_TOLERANCE
                            and alphas[first_index] < SVM_C)
            breaks_lower = (first_target * first_error > SMO_TOLERANCE
                            and alphas[first_index] > 0)
            if not (breaks_upper or breaks_lower):
                continue

            # Pick a random second sample, different from the first
            second_index = random.randrange(num_samples - 1)
            if second_index >= first_index:
                second_index += 1
            second_target = targets[second_index]
            second_error = (decision_value(second_index, alphas, targets,
                                           kernel_matrix, bias)
                            - second_target)
            old_first_alpha = alphas[first_index]
            old_second_alpha = alphas[second_index]

            # Work out the range the second alpha can move in while both
            # alphas stay between 0 and SVM_C
            if first_target != second_target:
                lower_bound = max(0.0, old_second_alpha - old_first_alpha)
                upper_bound = min(SVM_C,
                                  SVM_C + old_second_alpha - old_first_alpha)
            else:
                lower_bound = max(0.0,
                                  old_first_alpha + old_second_alpha - SVM_C)
                upper_bound = min(SVM_C, old_first_alpha + old_second_alpha)
            if lower_bound == upper_bound:
                continue

            # eta measures how the error changes as the second alpha moves;
            # it must be negative for the step to improve anything
            first_self_kernel = kernel_matrix[first_index][first_index]
            second_self_kernel = kernel_matrix[second_index][second_index]
            cross_kernel = kernel_matrix[first_index][second_index]
            eta = 2.0 * cross_kernel - first_self_kernel - second_self_kernel
            if eta >= 0:
                continue

            # Move the second alpha, clip it into range, then move the
            # first alpha by the opposite amount to keep the balance
            new_second_alpha = (old_second_alpha
                                - second_target
                                * (first_error - second_error) / eta)
            new_second_alpha = max(lower_bound,
                                   min(upper_bound, new_second_alpha))
            if (abs(new_second_alpha - old_second_alpha)
                    < ALPHA_CHANGE_THRESHOLD):
                continue
            new_first_alpha = (old_first_alpha
                               + first_target * second_target
                               * (old_second_alpha - new_second_alpha))
            alphas[first_index] = new_first_alpha
            alphas[second_index] = new_second_alpha

            # Update the bias so both samples give the correct output
            first_change = first_target * (new_first_alpha - old_first_alpha)
            second_change = (second_target
                             * (new_second_alpha - old_second_alpha))
            first_bias = (bias - first_error
                          - first_change * first_self_kernel
                          - second_change * cross_kernel)
            second_bias = (bias - second_error
                           - first_change * cross_kernel
                           - second_change * second_self_kernel)
            if 0 < new_first_alpha < SVM_C:
                bias = first_bias
            elif 0 < new_second_alpha < SVM_C:
                bias = second_bias
            else:
                bias = (first_bias + second_bias) / 2.0
            num_changed += 1

        if num_changed == 0:
            passes += 1
        else:
            passes = 0
    return alphas, bias


def select_digit_pair(features, labels, positive_digit, negative_digit):
    # Return only the samples labelled positive_digit or negative_digit,
    # with targets of POSITIVE_CLASS and NEGATIVE_CLASS.
    pair_samples = []
    pair_targets = []
    for sample, label in zip(features, labels):
        if label == positive_digit:
            pair_samples.append(sample)
            pair_targets.append(POSITIVE_CLASS)
        elif label == negative_digit:
            pair_samples.append(sample)
            pair_targets.append(NEGATIVE_CLASS)
    return pair_samples, pair_targets


def train_one_vs_one(train_features, train_labels):
    # Train one SVM for every pair of digits (45 in total) and return them
    # as a list of (positive_digit, negative_digit, support_samples,
    # support_weights, bias). Only the support vectors are kept, since the
    # other samples have no effect on predictions.
    machines = []
    for positive_digit in range(NUM_CLASSES):
        for negative_digit in range(positive_digit + 1, NUM_CLASSES):
            pair_samples, pair_targets = select_digit_pair(
                train_features, train_labels, positive_digit, negative_digit)
            kernel_matrix = build_kernel_matrix(pair_samples)
            alphas, bias = train_binary_svm(kernel_matrix, pair_targets)

            # Keep only the support vectors, so prediction is faster
            support_samples = []
            support_weights = []
            for sample, alpha, target in zip(pair_samples, alphas,
                                             pair_targets):
                if alpha > SUPPORT_VECTOR_THRESHOLD:
                    support_samples.append(sample)
                    support_weights.append(alpha * target)
            machines.append((positive_digit, negative_digit,
                             support_samples, support_weights, bias))
    return machines


def classify_svm(test_sample, machines):
    # Predict the digit for test_sample by letting all 45 pair SVMs vote.
    # Each machine votes for one digit of its pair, and the digit with the
    # most votes wins. Ties go to the smaller digit.
    votes = [0] * NUM_CLASSES
    for machine in machines:
        (positive_digit, negative_digit,
         support_samples, support_weights, bias) = machine
        decision_output = bias
        for support_sample, weight in zip(support_samples, support_weights):
            decision_output += weight * rbf_kernel(support_sample, test_sample)
        if decision_output >= 0:
            votes[positive_digit] += 1
        else:
            votes[negative_digit] += 1
    return votes.index(max(votes))


def run_svm_fold(train_features, train_labels, test_features, test_labels):
    # Train the one-vs-one SVMs on the training set, classify every test
    # sample and return a confusion matrix of the results.
    machines = train_one_vs_one(train_features, train_labels)
    confusion_matrix = create_confusion_matrix()
    for test_sample, true_label in zip(test_features, test_labels):
        predicted_label = classify_svm(test_sample, machines)
        confusion_matrix[true_label][predicted_label] += 1
    return confusion_matrix


def count_correct(confusion_matrix):
    # Return the number of correct predictions (the sum of the diagonal).
    total = 0
    for digit in range(NUM_CLASSES):
        total += confusion_matrix[digit][digit]
    return total


def print_confusion_matrix(title, confusion_matrix):
    # Print the confusion matrix as a table, true digits down the side and
    # predicted digits across the top.
    print(title)
    header = ROW_LABEL
    for digit in range(NUM_CLASSES):
        header += f"{digit:>{COLUMN_WIDTH}}"
    print(header)
    for true_digit in range(NUM_CLASSES):
        row = f"{true_digit:>{len(ROW_LABEL)}}"
        for count in confusion_matrix[true_digit]:
            row += f"{count:>{COLUMN_WIDTH}}"
        print(row)


def main():
    # Load both data sets and run each algorithm that is switched on,
    # printing confusion matrices and two-fold accuracy for each.
    first_features, first_labels = load_data_set(FIRST_DATA_FILE)
    second_features, second_labels = load_data_set(SECOND_DATA_FILE)
    print_data_set_summary(FIRST_DATA_FILE, first_features, first_labels)
    print_data_set_summary(SECOND_DATA_FILE, second_features, second_labels)

    if RUN_BASELINE:
        # Fold one: train on the first set, test on the second
        print("Running fold 1...")
        first_matrix = run_fold(first_features, first_labels,
                                second_features, second_labels)
        first_correct = count_correct(first_matrix)
        first_total = len(second_labels)
        first_percentage = first_correct / first_total * PERCENT
        print_confusion_matrix("Fold 1 confusion matrix:", first_matrix)
        print(f"Fold 1: {first_correct} / {first_total} "
              f"({first_percentage:.2f}%)")

        # Fold two: train on the second set, test on the first
        print("Running fold 2...")
        second_matrix = run_fold(second_features, second_labels,
                                 first_features, first_labels)
        second_correct = count_correct(second_matrix)
        second_total = len(first_labels)
        second_percentage = second_correct / second_total * PERCENT
        print_confusion_matrix("Fold 2 confusion matrix:", second_matrix)
        print(f"Fold 2: {second_correct} / {second_total} "
              f"({second_percentage:.2f}%)")

        average_percentage = ((first_percentage + second_percentage)
                              / NUM_FOLDS)
        print(f"Average accuracy: {average_percentage:.2f}%")

    if RUN_KNN:
        # k-NN: test every distance measure with every k value
        distance_measures = [("Euclidean", squared_euclidean_distance),
                             ("Manhattan", manhattan_distance),
                             ("Cosine", cosine_distance)]
        print(f"{'Distance':<10} | {'k':>2} | {'Fold 1':>6} | "
              f"{'Fold 2':>6} | {'Average %':>9}")
        for distance_name, distance_function in distance_measures:
            print("Running k-NN with " + distance_name + "...")
            first_matrices = run_knn_fold(first_features, first_labels,
                                          second_features, second_labels,
                                          distance_function)
            second_matrices = run_knn_fold(second_features, second_labels,
                                           first_features, first_labels,
                                           distance_function)
            for k_index, k_value in enumerate(K_VALUES):
                first_correct = count_correct(first_matrices[k_index])
                second_correct = count_correct(second_matrices[k_index])
                average = (first_correct / len(second_labels)
                           + second_correct / len(first_labels)
                           ) / NUM_FOLDS * PERCENT
                print(f"{distance_name:<10} | {k_value:>2} | "
                      f"{first_correct:>6} | {second_correct:>6} | "
                      f"{average:>9.2f}")

    if RUN_SVM:
        # SVM: one-vs-one with RBF kernel
        print("Running SVM fold 1 (this takes several minutes)...")
        first_svm_matrix = run_svm_fold(first_features, first_labels,
                                        second_features, second_labels)
        first_svm_correct = count_correct(first_svm_matrix)
        first_svm_percentage = (first_svm_correct / len(second_labels)
                                * PERCENT)
        print_confusion_matrix("SVM fold 1 confusion matrix:",
                               first_svm_matrix)
        print(f"SVM fold 1: {first_svm_correct} / {len(second_labels)} "
              f"({first_svm_percentage:.2f}%)")

        print("Running SVM fold 2 (this takes several minutes)...")
        second_svm_matrix = run_svm_fold(second_features, second_labels,
                                         first_features, first_labels)
        second_svm_correct = count_correct(second_svm_matrix)
        second_svm_percentage = (second_svm_correct / len(first_labels)
                                 * PERCENT)
        print_confusion_matrix("SVM fold 2 confusion matrix:",
                               second_svm_matrix)
        print(f"SVM fold 2: {second_svm_correct} / {len(first_labels)} "
              f"({second_svm_percentage:.2f}%)")

        svm_average = ((first_svm_percentage + second_svm_percentage)
                       / NUM_FOLDS)
        print(f"SVM average accuracy: {svm_average:.2f}%")


if __name__ == "__main__":
    main()